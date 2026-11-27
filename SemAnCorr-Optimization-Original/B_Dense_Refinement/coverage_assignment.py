"""Jointly minimize edge failures and preserve template coverage on each color class."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
import json

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from audit import ARCHIVE, BASES, ROOT, descriptors, graph, mesh, read, stem
from landmark_refine import save
from repair import appearance_mask, dense, stats, tree

SOURCE_MAPS = ROOT / "joint_fusion/results"
SPECTRAL = ROOT / "spectral_propagation"
OUTPUT = ROOT / "coverage_assignment"
METRICS = ("sacc", "cont", "cov", "gcs")


@lru_cache(maxsize=1)
def similarity_cache(source, target):
    src, sv = dense(source)
    tgt, tv = dense(target)
    known = np.full((len(tgt), len(src)), np.nan, dtype=np.float32)
    result = known.ravel()

    def score(t, s):
        shape = t.shape
        key = (tv[t] * len(src) + sv[s]).ravel()
        missing = np.unique(key[np.isnan(result[key])])
        for lo in range(0, len(missing), 512):
            p = missing[lo:lo + 512]
            result[p] = np.einsum("ij,ij->i", tgt[p // len(src)], src[p % len(src)])
        return result[key].reshape(shape)

    return score


def cached_gate(source, target, initial):
    score = similarity_cache(source, target)
    ring, _, _ = graph(source)
    region, _ = descriptors(source)
    ids = np.arange(len(initial))
    base = score(ids, initial)
    candidates = ring[initial]
    local = (candidates >= 0) & (region[candidates] == region[initial, None])
    row, col = np.nonzero(local)
    delta = np.full(candidates.shape, np.nan, dtype=np.float32)
    delta[row, col] = np.abs(score(row, candidates[row, col]) - base[row])
    available = local.any(axis=1)
    band = np.zeros(len(initial), dtype=np.float32)
    band[available] = np.nanmedian(delta[available], axis=1)
    floor = base - band - 1e-6

    def apply(allowed, target_ids, choices):
        row, col = np.nonzero(allowed)
        ids = target_ids[row]
        allowed[row, col] = score(ids, choices[row, col]) >= floor[ids]

    return apply


def fast_lengths(left, right):
    delta = left[..., 0] - right[..., 0]
    distance = delta * delta
    for coord in (1, 2):
        delta = left[..., coord] - right[..., coord]
        distance += delta * delta
    return np.sqrt(distance, out=distance)


def minimum_assignment(options, cost, required, template_size):
    """Return an exact minimum-cost assignment for one independent vertex group."""
    rows = np.arange(len(options))
    best = cost.argmin(1)
    selected = options[rows, best].copy()
    if not len(required) or np.isin(required, selected).all():
        return selected
    identities = np.full(template_size, -1, dtype=np.int64)
    identities[required] = np.arange(len(required))
    slot = identities[options]
    samples, columns = np.nonzero((slot >= 0) & np.isfinite(cost))
    coverage = slot[samples, columns]
    relative = cost[samples, columns] - cost[samples, best[samples]]
    # Options from different proposal fields can intentionally name the same vertex.
    _, unique = np.unique(coverage * len(rows) + samples, return_index=True)
    assignment = coo_matrix(
        (relative[unique] + 1e-8, (coverage[unique], samples[unique])),
        shape=(len(required), len(options)),
    ).tocsr()
    slots, representatives = min_weight_full_bipartite_matching(assignment)
    selected[representatives] = required[slots]
    assert np.isin(required, selected).all()
    return selected


def candidate_cost(source, target, sx, initial, ids, options, valid, landed, rest, old_failed, limit,
                   total, gate):
    degree = valid.sum(1)
    old = options[:, 0]
    xyz = sx[landed]
    left, right = sx[options, None], xyz[:, None]
    length = fast_lengths(left, right) if gate is not None else np.linalg.norm(left - right, axis=3)
    source_region, _ = descriptors(source)
    admissible = source_region[options] == source_region[initial[ids, None]]
    pairwise = valid[:, None]
    failures = ((length > limit) & pairwise).sum(2)
    coincidence = ((options[:, :, None] == landed[:, None]) & pairwise).sum(2)
    previous_coincidence = ((old[:, None] == landed) & valid).sum(1)
    admissible &= coincidence <= previous_coincidence[:, None]
    admissible &= failures <= old_failed[:, None]
    admissible[:, 0] = False
    if gate is None:
        appearance_mask(admissible, ids, options, initial[ids], source, target, local_band=True)
    else:
        gate(admissible, ids, options)
    admissible[:, 0] = True
    distortion = np.where(pairwise, np.minimum(np.abs(length - rest[:, None]) / limit, 1), 0)
    secondary = distortion.sum(2) / degree[:, None]
    # Every sum of tie-break costs is less than one changed failure.
    cost = failures + secondary / (total + 1)
    cost[~admissible] = np.inf
    return cost


def improve(source, target, initial, proposals, sweeps=5, accelerated=False, pinned=None):
    sx, _, _, limit = mesh(source)
    tx, _, _, target_limit = mesh(target)
    neighbors, degree, colors = graph(target)
    source_tree = tree(source)
    if proposals is None:
        seeds = initial[:, None]
    else:
        seeds = np.column_stack((initial, proposals))
    static = source_tree.query(sx[seeds], k=8)[1].reshape(len(tx), -1)
    p2p = initial.copy()
    occupancy = np.bincount(p2p, minlength=len(sx))
    report = Counter()
    movable = degree > 0
    if pinned is not None:
        movable[pinned] = False
    gate = cached_gate(source, target, initial) if accelerated else None
    for _ in range(sweeps):
        moved = 0
        for color in colors:
            ids = color[movable[color]]
            if not len(ids):
                continue
            old = p2p[ids]
            ring = neighbors[ids, :degree[ids].max()]
            valid = ring >= 0
            landed = p2p[ring]
            xyz = sx[landed]
            before = np.linalg.norm(sx[old, None] - xyz, axis=2)
            old_failed = np.sum((before > limit) & valid, axis=1)
            active = old_failed > 0
            ids, old, ring, valid, landed, xyz, old_failed = (
                array[active] for array in (ids, old, ring, valid, landed, xyz, old_failed))
            if not len(ids):
                continue
            center = (xyz * valid[..., None]).sum(1) / degree[ids, None]
            near = source_tree.query(center, k=8)[1]
            dynamic = source_tree.query(sx[old], k=8)[1]
            options = np.column_stack((old, static[ids], dynamic, near, landed))
            rest = np.linalg.norm(tx[ids, None] - tx[ring], axis=2) * limit / target_limit
            if not accelerated:
                cost = candidate_cost(source, target, sx, initial, ids, options, valid, landed, rest,
                                      old_failed, limit, len(ids), None)
            else:
                # Keep one matching over the full color. Defer padding large valences until matching.
                cost = np.full(options.shape, np.inf)
                neighbors_start = options.shape[1] - ring.shape[1]
                buckets = np.floor(np.log2(degree[ids])).astype(int)
                for bucket in np.unique(buckets):
                    rows = np.flatnonzero(buckets == bucket)
                    width = degree[ids[rows]].max()
                    columns = np.arange(neighbors_start + width)
                    if width < ring.shape[1]:
                        # The old candidate layout used the last mapping for all padding indices.
                        columns = np.r_[columns, options.shape[1] - 1]
                    selected = np.ix_(rows, columns)
                    cost[selected] = candidate_cost(
                        source, target, sx, initial, ids[rows], options[selected], valid[rows, :width],
                        landed[rows, :width], rest[rows, :width], old_failed[rows], limit, len(ids), gate)
            complement = occupancy - np.bincount(old, minlength=len(sx))
            required = np.flatnonzero((occupancy > 0) & (complement == 0))
            new = minimum_assignment(options, cost, required, len(sx))
            updated = new != old
            moved += int(updated.sum())
            if updated.any():
                report["groups_with_moves"] += 1
            p2p[ids] = new
            occupancy = complement + np.bincount(new, minlength=len(sx))
        report["sweeps"] += 1
        report["moves"] += moved
        if not moved:
            break
    assert np.isin(np.unique(initial), p2p).all()
    return p2p, dict(report)


def pilot():
    OUTPUT.mkdir(exist_ok=True)
    records = []
    for case in read(ROOT / "cases.json"):
        _, source, target = case["case"].split("__")
        for arm in BASES:
            key = stem(arm, source, target)
            incumbent = np.load(SOURCE_MAPS / (key + ".npy"), allow_pickle=False)
            spectral = np.column_stack([
                np.load(SPECTRAL / (key + suffix + ".npy"), allow_pickle=False)
                for suffix in ("", "_region", "_coverage")
            ])
            row = dict(key=key)
            original = stats(incumbent, source, target)
            row["start"] = {k: original[k] for k in METRICS}
            for label, hints in (("local_control", None), ("spectral_assignment", spectral)):
                candidate, details = improve(source, target, incumbent, hints)
                final = stats(candidate, source, target)
                assert final["cont"] >= original["cont"]
                assert final["coincident_edges"] <= original["coincident_edges"]
                row[label] = {k: final[k] for k in METRICS} | details
                np.save(OUTPUT / (key + "_" + label + ".npy"), candidate, allow_pickle=False)
            records.append(row)
    data = json.dumps(records, indent=2)
    (OUTPUT / "probe.json").write_text(data, encoding="utf8")
    print(data)


def batch(pair, accelerated=False):
    source, target = pair
    statuses = []
    for arm in BASES:
        key = stem(arm, source, target)
        filename = key + ".json"
        output_path = OUTPUT / "results" / filename
        prior = read(SOURCE_MAPS / filename)
        statuses.append(prior["status"])
        if output_path.is_file():
            continue
        if prior["status"] != "ok":
            save(output_path, prior)
            continue
        current = np.load(SOURCE_MAPS / (key + ".npy"), allow_pickle=False)
        candidate, diagnostic = improve(source, target, current, None, accelerated=accelerated)
        measured = stats(candidate, source, target)
        assert all(measured[k] >= prior["refined"][k] for k in ("cont", "cov"))
        assert measured["coincident_edges"] <= prior["refined"]["coincident_edges"]
        save(output_path,
             prior | dict(coverage=prior["refined"], refined=measured,
                          changed=int(np.count_nonzero(candidate != current)), assignment=diagnostic),
             candidate)
    return statuses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--accelerated", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if not args.full:
        pilot()
        return
    (OUTPUT / "results").mkdir(parents=True, exist_ok=True)
    pairs = read(ARCHIVE / "pairs.json")
    tally = Counter()
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        task = partial(batch, accelerated=args.accelerated)
        for count, statuses in enumerate(workers.map(task, pairs, chunksize=2), 1):
            tally.update(statuses)
            if count % 20 == 0 or count == len(pairs):
                print(count, len(pairs), dict(tally), flush=True)


if __name__ == "__main__":
    main()
