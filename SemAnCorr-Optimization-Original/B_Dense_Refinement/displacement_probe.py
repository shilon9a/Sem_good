"""Evaluate a coherent mesh displacement against the same-budget local refinement."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from anchor_support import unsupported_pins
from audit import ARCHIVE, BASES, ROOT, descriptors, maps, mesh, read, stem
from landmark_refine import output_path, save
from repair import refine, stats


METRICS = ("sacc", "cont", "cov", "gcs")
OUTPUT = ROOT / "displacement"


def align(x, y, w, cutoff):
    """Fit a proper similarity with Huber weights on the existing correspondences."""
    weight = w.copy()
    for _ in range(5):
        xc = np.average(x, weights=weight, axis=0)
        yc = np.average(y, weights=weight, axis=0)
        xx, yy = x - xc, y - yc
        u, singular, vt = np.linalg.svd((xx * weight[:, None]).T @ yy)
        sign = np.ones(3)
        sign[-1] = np.linalg.det(u @ vt)
        scale = np.dot(singular, sign) / np.sum(weight * np.sum(xx ** 2, axis=1))
        aligned = scale * (xx @ ((u * sign) @ vt)) + yc
        error = np.linalg.norm(aligned - y, axis=1)
        huber_radius = max(cutoff, np.median(error[w > 0]))
        weight = w * np.minimum(1, huber_radius / np.maximum(error, 1e-12))
    return aligned


def proposals(sx, tx, edges, target_region, source_region, mapping, cutoff, target_cutoff):
    observed = sx[mapping]
    i, j = edges.T
    rest = np.linalg.norm(tx[i] - tx[j], axis=1) * cutoff / target_cutoff
    mapped = np.linalg.norm(observed[i] - observed[j], axis=1)
    within = target_region[i] == target_region[j]
    short = within & (rest <= cutoff)
    good = short & (mapped <= cutoff) & (mapping[i] != mapping[j])
    degree = np.bincount(edges[short].ravel(), minlength=len(tx))
    agreement = np.bincount(edges[good].ravel(), minlength=len(tx))
    reliability = agreement / np.maximum(degree, 1)
    reliability[agreement * 2 < degree] = 0
    multiplicity = np.bincount(mapping, minlength=len(sx))[mapping]
    data_weight = reliability / multiplicity
    candidates = np.repeat(mapping[:, None], 8, axis=1)
    if np.count_nonzero(data_weight) < 3 or not np.any(np.ptp(tx[data_weight > 0], axis=0)):
        return candidates

    aligned = align(tx, observed, data_weight, cutoff)
    residual = observed - aligned
    left, right = edges[within].T
    edge_weight = np.minimum(1, cutoff / np.maximum(rest[within], 1e-12))
    adjacency = coo_matrix((np.tile(edge_weight, 2), (np.r_[left, right], np.r_[right, left])),
                           shape=(len(tx), len(tx))).tocsr()
    degree_weight = np.asarray(adjacency.sum(axis=1)).ravel()
    laplace = diags(degree_weight) - adjacency
    # The small diagonal gives an unanchored component zero displacement.
    system = (laplace + diags(data_weight + 1e-6)).tocsc()
    field = spsolve(system, data_weight[:, None] * residual)
    locations = aligned + field
    landing_region = source_region[mapping]
    for region in np.unique(landing_region):
        ids = np.flatnonzero(landing_region == region)
        pool = np.flatnonzero(source_region == region)
        k = min(len(pool), candidates.shape[1])
        projected = cKDTree(sx[pool]).query(locations[ids], k=list(range(1, k + 1)))[1]
        candidates[ids, :k] = pool[projected]
    return candidates


def evaluate(key):
    arm, source, target = key.split("__")
    previous = ROOT / "cycle/results" / (key + ".npy")
    support = output_path("supported_pins", key).with_suffix(".npy")
    initial = np.load(support, allow_pickle=False)
    native, smooth, _, fixed = maps(arm, source, target)
    released = unsupported_pins(source, target, np.load(previous, allow_pickle=False), fixed)
    pins = np.setdiff1d(fixed, released)
    path = ROOT / "reverse_results" / (key + ".npy")
    reverse = np.load(path, allow_pickle=False) if path.is_file() else None
    sx, _, _, cutoff = mesh(source)
    tx, edges, _, target_cutoff = mesh(target)
    source_region, _ = descriptors(source)
    target_region, _ = descriptors(target)
    candidate = proposals(sx, tx, edges, target_region, source_region, initial, cutoff, target_cutoff)
    assert np.all(source_region[candidate] == source_region[initial[:, None]])
    i, j = edges.T

    def failures(mapping):
        return np.linalg.norm(sx[mapping[i]] - sx[mapping[j]], axis=1) > cutoff

    before = failures(initial)
    score = stats(initial, source, target)
    results = {"initial": {k: score[k] for k in METRICS}}
    records = {}
    runs = {}
    mappings = {}
    for label, extra in (("same_budget", None), ("displacement", candidate)):
        end = refine(source, target, native, smooth, initial, pins, constrained=True, relocate=True,
                     reverse=reverse, spectral=extra)
        assert np.array_equal(end[pins], initial[pins])
        score = stats(end, source, target)
        results[label] = score
        assert all(score[k] >= results["initial"][k] for k in ("cont", "cov"))
        after = failures(end)
        records[label] = dict(moved=int(np.count_nonzero(end != initial)),
                              repaired=int(np.count_nonzero(before & ~after)),
                              lost=int(np.count_nonzero(~before & after)))
        runs[label] = after
        mappings[label] = end
    records["net_edges_over_control"] = int(runs["same_budget"].sum() - runs["displacement"].sum())
    return dict(case=key, scores=results, edges=records), mappings


def execute(pair):
    source, target = pair
    statuses = []
    for arm in BASES:
        key = stem(arm, source, target)
        path = OUTPUT / "results" / (key + ".json")
        prior = read(output_path("supported_pins", key))
        statuses.append(prior["status"])
        if path.is_file():
            continue
        if prior["status"] != "ok":
            save(path, prior)
            continue
        evidence, selections = evaluate(key)
        save(OUTPUT / "control" / path.name, evidence["scores"]["same_budget"], selections["same_budget"])
        save(path, prior | dict(coverage=prior["refined"], refined=evidence["scores"]["displacement"],
                                changed=evidence["edges"]["displacement"]["moved"],
                                added_edges=evidence["edges"]["net_edges_over_control"]),
             selections["displacement"])
    return statuses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if not args.full:
        rows = [evaluate(case["case"])[0] for case in read(ROOT / "cases.json")]
        data = json.dumps(rows, indent=2)
        (ROOT / "displacement_probe.json").write_text(data, encoding="utf8")
        print(data)
        return
    for folder in ("results", "control"):
        (OUTPUT / folder).mkdir(parents=True, exist_ok=True)
    pairs = read(ARCHIVE / "pairs.json")
    total = Counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for number, statuses in enumerate(pool.map(execute, pairs, chunksize=2), 1):
            total.update(statuses)
            if number % 25 == 0 or number == len(pairs):
                print(number, len(pairs), dict(total), flush=True)


if __name__ == "__main__":
    main()
