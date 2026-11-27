"""Fuse two dense maps with binary graph cuts on the observation mesh."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, maximum_flow
from scipy.spatial import cKDTree

from anchor_support import unsupported_pins
from audit import ARCHIVE, BASES, ROOT, descriptors, maps, mesh, read, stem
from displacement_probe import align
from landmark_refine import save
from repair import dense, stats


OUTPUT = ROOT / "joint_fusion"
START = ROOT / "displacement/results"
METRICS = ("sacc", "cont", "cov", "gcs")


def cut(edges, costs, unary):
    """Minimize a tangent submodular upper bound on the binary energy."""
    first, second = edges.T
    e00, e01, e10, e11 = costs.T
    # Raise mixed states for non-submodular edges. Constant decisions retain their costs.
    mixed_increase = np.maximum(e00 + e11 - e01 - e10, 0) / 2
    e01 = e01 + mixed_increase
    e10 = e10 + mixed_increase
    weight = np.maximum((e01 + e10 - e00 - e11) / 2, 0)
    change = unary.copy()
    np.add.at(change, first, e10 - e00 - weight)
    np.add.at(change, second, e01 - e00 - weight)
    vertices = np.arange(len(change))
    start, sink = len(change), len(change) + 1
    row = np.r_[first, second, np.full(len(change), start), vertices]
    col = np.r_[second, first, vertices, np.full(len(change), sink)]
    values = np.r_[weight, weight, np.maximum(change, 0), np.maximum(-change, 0)]
    capacity = coo_matrix((np.rint(values * 8192).astype(np.int64), (row, col)),
                          shape=(sink + 1, sink + 1)).tocsr()
    capacity.eliminate_zeros()
    residual = capacity - maximum_flow(capacity, start, sink).flow
    source_set = breadth_first_order((residual > 0).tocsr(), start, return_predecessors=False)
    switch = np.ones(len(change), dtype=bool)
    switch[source_set[source_set < start]] = False
    return switch


def select_components(edges, start, other, switch, sx, cutoff):
    """Commit a group only if the original continuity improves and coverage holds."""
    swaps = np.flatnonzero(switch & (start != other))
    result = start.copy()
    report = Counter(suggested=len(swaps))
    if not len(swaps):
        return result, report
    ids = np.full(len(start), -1, dtype=np.int64)
    ids[swaps] = np.arange(len(swaps))
    links = ids[edges]
    within = links[(links >= 0).all(axis=1)]
    graph = coo_matrix((np.ones(len(within)), (within[:, 0], within[:, 1])),
                       shape=(len(swaps), len(swaps))).tocsr()
    n, labels = connected_components(graph, directed=False)
    groups = np.full(len(start), -1, dtype=np.int64)
    groups[swaps] = labels
    affected = groups[edges].max(axis=1)
    by_group = np.argsort(affected, kind="stable")
    by_vertex = np.argsort(labels, kind="stable")
    edge_offsets = np.r_[0, np.cumsum(np.bincount(affected + 1, minlength=n + 1))]
    node_offsets = np.r_[0, np.cumsum(np.bincount(labels, minlength=n))]
    occ = np.bincount(start, minlength=len(sx))
    report["suggested_groups"] = n
    for group in range(n):
        vertices = swaps[by_vertex[node_offsets[group]:node_offsets[group + 1]]]
        arc = edges[by_group[edge_offsets[group + 1]:edge_offsets[group + 2]]]
        old = result[arc]
        proposed = np.where(groups[arc] == group, other[arc], old)
        first = np.linalg.norm(sx[old[:, 0]] - sx[old[:, 1]], axis=1)
        second = np.linalg.norm(sx[proposed[:, 0]] - sx[proposed[:, 1]], axis=1)
        gain = np.count_nonzero(first > cutoff) - np.count_nonzero(second > cutoff)
        if gain <= 0:
            report["rejected_cont"] += 1
            continue
        if np.count_nonzero(proposed[:, 0] == proposed[:, 1]) > np.count_nonzero(old[:, 0] == old[:, 1]):
            report["rejected_coincidence"] += 1
            continue
        old_slots, new_slots = result[vertices], other[vertices]
        slot, local = np.unique(np.r_[old_slots, new_slots], return_inverse=True)
        k = len(vertices)
        occupancy = (occ[slot] + np.bincount(local[k:], minlength=len(slot))
                     - np.bincount(local[:k], minlength=len(slot)))
        if np.count_nonzero(occupancy) < np.count_nonzero(occ[slot]):
            report["rejected_coverage"] += 1
            continue
        occ[slot] = occupancy
        result[vertices] = new_slots
        report["changed"] += k
        report["accepted_groups"] += 1
        report["net_cont_edges"] += int(gain)
        report["largest_group"] = max(report["largest_group"], k)
    return result, report


def geometry_proposal(_source, _target, xyz, observed, start, source_region, pins, cutoff):
    weights = np.zeros(len(start))
    weights[pins] = 1 / np.bincount(start, minlength=len(xyz))[start[pins]]
    alternative = start.copy()
    if len(pins) < 3 or not np.any(np.ptp(observed[pins], axis=0)):
        return alternative
    registered = align(observed, xyz[start], weights, cutoff)
    region = source_region[start]
    for label in np.unique(region):
        target_ids = np.flatnonzero(region == label)
        source_ids = np.flatnonzero(source_region == label)
        neighbor = cKDTree(xyz[source_ids]).query(registered[target_ids])[1]
        alternative[target_ids] = source_ids[neighbor]
    return alternative


def run_case(key, geometry=True, candidate_builder=geometry_proposal, start_dir=START, freeze_dense=True,
             commit=select_components):
    arm, source, target = key.split("__")
    path = start_dir / (key + ".npy")
    initial = np.load(path, allow_pickle=False)
    _, alternative, _, fixed = maps(arm, source, target)
    pins = np.empty(0, dtype=np.int64)
    if freeze_dense:
        original_cycle = np.load(ROOT / "cycle/results" / path.name, allow_pickle=False)
        pins = np.setdiff1d(fixed, unsupported_pins(source, target, original_cycle, fixed))
    xyz, _, _, cutoff = mesh(source)
    observed, edges, _, target_cutoff = mesh(target)
    ls, _ = descriptors(source)
    alternate = (candidate_builder(source, target, xyz, observed, initial, ls, pins, cutoff) if geometry
                 else alternative.copy())
    alternate[ls[alternate] != ls[initial]] = initial[ls[alternate] != ls[initial]]
    alternate[pins] = initial[pins]
    editable = np.flatnonzero(alternate != initial)
    u, v = edges.T
    rest = np.linalg.norm(observed[u] - observed[v], axis=1) * cutoff / target_cutoff
    src_dino, src_lookup = dense(source)
    tgt_dino, tgt_lookup = dense(target)
    unary = np.zeros(len(initial))
    degrees = np.bincount(edges.ravel(), minlength=len(initial))
    for lo in range(0, len(editable), 512):
        q = editable[lo:lo + 512]
        old = src_dino[src_lookup[initial[q]]]
        new = src_dino[src_lookup[alternate[q]]]
        improvement = np.einsum("ij,ij->i", tgt_dino[tgt_lookup[q]], new - old)
        unary[q] = degrees[q] * np.maximum(-improvement, 0)

    def pair_cost(old, new):
        length = np.linalg.norm(xyz[old] - xyz[new], axis=1)
        distortion = np.minimum(np.abs(length - rest) / cutoff, 1)
        return (length > cutoff).astype(float) + .25 * distortion + (old == new)

    endpoints = [(initial[u], initial[v]), (initial[u], alternate[v]),
                 (alternate[u], initial[v]), (alternate[u], alternate[v])]
    costs = np.column_stack([pair_cost(a, b) for a, b in endpoints])
    decisions = cut(edges, costs, unary)
    updated, info = commit(edges, initial, alternate, decisions, xyz, cutoff)
    baseline = stats(initial, source, target)
    measured = stats(updated, source, target)
    assert np.array_equal(updated[pins], initial[pins])
    assert all(measured[k] >= baseline[k] for k in ("cont", "cov"))
    assert measured["coincident_edges"] <= baseline["coincident_edges"]
    info["candidates"] = len(editable)
    info["old_noncoincident_failed_alternate_continuous"] = int(np.count_nonzero(
        (costs[:, 0] >= 1) & (initial[u] != initial[v]) &
        (costs[:, 3] < 1) & (alternate[u] != alternate[v])))
    return baseline, measured, dict(info), updated


def execute(pair):
    source, target = pair
    outcomes = []
    for arm in BASES:
        key = stem(arm, source, target)
        name = key + ".json"
        path = OUTPUT / "results" / name
        prior = read(START / name)
        outcomes.append(prior["status"])
        if path.is_file():
            continue
        if prior["status"] != "ok":
            save(path, prior)
            continue
        start, measured, diagnostic, selected = run_case(key)
        assert start == prior["refined"]
        save(path, prior | dict(coverage=start, refined=measured,
                                changed=diagnostic.get("changed", 0), fusion=diagnostic), selected)
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--probe-old-smoothing", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    if not args.full:
        rows = []
        for row in read(ROOT / "cases.json"):
            for base in BASES:
                key = stem(base, *row["case"].split("__")[1:])
                initial, measured, info, _ = run_case(key, geometry=not args.probe_old_smoothing)
                rows.append(dict(key=key, baseline={k: initial[k] for k in METRICS},
                                 measured={k: measured[k] for k in METRICS}, info=info))
        data = json.dumps(rows, indent=2)
        name = "probe.json" if args.probe_old_smoothing else "geometry_probe.json"
        (OUTPUT / name).write_text(data, encoding="utf8")
        print(data)
        return
    (OUTPUT / "results").mkdir(exist_ok=True)
    pairs = read(ARCHIVE / "pairs.json")
    outcomes = Counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for count, statuses in enumerate(pool.map(execute, pairs, chunksize=2), 1):
            outcomes.update(statuses)
            if count % 25 == 0 or count == len(pairs):
                print(count, len(pairs), dict(outcomes), flush=True)


if __name__ == "__main__":
    main()
