"""Coverage-preserving refinement of discontinuous dense correspondences."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

from audit import ARCHIVE, BASES, COVERAGE, ROOT, descriptors, graph, maps, mesh, read, stem
from run_coverage import stats


@lru_cache(maxsize=16)
def tree(name):
    return cKDTree(mesh(name)[0])


@lru_cache(maxsize=8)
def dense(name):
    with np.load(ARCHIVE / "inputs" / (name + ".npz"), allow_pickle=False) as data:
        features = data["dino_features"].astype(np.float32)
        sample = data["v2s"]
    features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
    return features, sample


def appearance_mask(allowed, target_ids, candidates, reference, source, target, local_band=False):
    si, ci = np.nonzero(allowed)
    if not len(si):
        return
    src, src_samples = dense(source)
    tgt, tgt_samples = dense(target)
    target_vectors = tgt[tgt_samples[target_ids]]
    original = np.einsum("ij,ij->i", target_vectors, src[src_samples[reference]])
    band = np.zeros(len(reference), dtype=np.float32)
    if local_band:
        region, _ = descriptors(source)
        neighbors, degree, _ = graph(source)
        row = np.unique(si)
        ring = neighbors[reference[row], :degree[reference[row]].max()]
        good = (ring >= 0) & (region[ring] == region[reference[row, None]])
        i, j = np.nonzero(good)
        changes = np.full(ring.shape, np.nan, dtype=np.float32)
        for start in range(0, len(i), 512):
            rv, col = i[start:start + 512], j[start:start + 512]
            similarities = np.einsum("ij,ij->i", target_vectors[row[rv]], src[src_samples[ring[rv, col]]])
            changes[rv, col] = np.abs(similarities - original[row[rv]])
        usable = good.any(axis=1)
        band[row[usable]] = np.nanmedian(changes[usable], axis=1)
    for start in range(0, len(si), 512):
        row, col = si[start:start + 512], ci[start:start + 512]
        proposed = np.einsum("ij,ij->i", target_vectors[row], src[src_samples[candidates[row, col]]])
        slack = band[row]
        if local_band:
            slack = slack * (region[candidates[row, col]] == region[reference[row]])
        allowed[row, col] = proposed >= original[row] - slack - 1e-6


def refine(source, target, native, smooth, coverage, fixed, constrained=False, relocate=False,
           reverse=None, spectral=None, local_appearance_band=False):
    sx, _, _, scale_s = mesh(source)
    tx, _, _, scale_t = mesh(target)
    neighbors, degree, colors = graph(target)
    sr, se = descriptors(source)
    tr, te = descriptors(target)
    affinity = te @ se.T
    free = np.ones(len(tx), dtype=bool)
    free[fixed] = False
    p = coverage.copy()
    occupancy = np.bincount(p, minlength=len(sx))
    start_occupancy = occupancy.copy()
    rest = np.linalg.norm(tx[:, None] - tx[neighbors], axis=2) * scale_s / scale_t
    tolerance = 1e-12 * (scale_s / 2) ** 2
    inverse_tree = cKDTree(tx[reverse]) if reverse is not None else None
    for _ in range(5):
        updates = 0
        vacant = np.flatnonzero(occupancy == 0)
        vacant_tree = cKDTree(sx[vacant]) if relocate and len(vacant) >= 8 else None
        for vertices in colors:
            eligible = (occupancy[p[vertices]] > 1) | relocate
            vertices = vertices[free[vertices] & eligible & (degree[vertices] > 0)]
            for start in range(0, len(vertices), 192):
                ids = vertices[start:start + 192]
                old = p[ids]
                if not len(ids):
                    continue
                width = degree[ids].max()
                adjacent = neighbors[ids, :width]
                valid = adjacent >= 0
                rest_local = rest[ids, :width]
                matched = p[adjacent]
                y = sx[matched]
                old_len = np.linalg.norm(sx[old, None] - y, axis=2)
                # Measured stretch on each original edge identifies outliers.
                stretch = np.where(valid, old_len - rest_local, 0)
                suspect = np.max(stretch, axis=1) > scale_s / 2
                if constrained:
                    suspect |= np.any((old_len > scale_s) & (rest_local <= scale_s) & valid, axis=1)
                if not suspect.any():
                    continue
                old, ids, valid, y, old_len, matched, rest_local = (
                    item[suspect] for item in (old, ids, valid, y, old_len, matched, rest_local))
                center = np.sum(y * valid[:, :, None], axis=1) / valid.sum(axis=1, keepdims=True)
                geometric = tree(source).query(center, k=8)[1]
                if vacant_tree is not None:
                    singleton = occupancy[old] == 1
                    if singleton.any():
                        geometric[singleton] = vacant[vacant_tree.query(center[singleton], k=8)[1]]
                candidates = np.concatenate((native[ids, None], smooth[ids, None], geometric, matched), axis=1)
                allowed = np.concatenate((np.ones((len(ids), 10), dtype=bool), valid), axis=1)
                if spectral is not None:
                    proposed = spectral[ids]
                    candidates = np.concatenate((candidates, proposed), axis=1)
                    allowed = np.concatenate((allowed, np.ones_like(proposed, dtype=bool)), axis=1)
                if inverse_tree is not None:
                    inverse_candidates = inverse_tree.query(tx[ids], k=8)[1]
                    candidates = np.concatenate((candidates, inverse_candidates), axis=1)
                    allowed = np.concatenate((allowed, np.ones_like(inverse_candidates, dtype=bool)), axis=1)
                    old_cycle = np.linalg.norm(tx[reverse[old]] - tx[ids], axis=1)
                    new_cycle = np.linalg.norm(tx[reverse[candidates]] - tx[ids, None], axis=2)
                    allowed &= new_cycle <= np.maximum(old_cycle, scale_t)[:, None]
                if relocate:
                    allowed &= (occupancy[old, None] > 1) | (occupancy[candidates] == 0)
                # Source and target region embeddings are frozen model outputs.
                original_affinity = affinity[tr[ids], sr[coverage[ids]]]
                allowed &= affinity[tr[ids, None], sr[candidates]] >= original_affinity[:, None] - 1e-9
                lengths = np.linalg.norm(sx[candidates, None] - y[:, None], axis=3)
                before = np.sum(np.where(valid, (old_len - rest_local) ** 2, 0), axis=1)
                after = np.sum(np.where(valid[:, None], (lengths - rest_local[:, None]) ** 2, 0), axis=2)
                coincident_before = np.count_nonzero((old[:, None] == matched) & valid, axis=1)
                coincident_after = np.count_nonzero((candidates[:, :, None] == matched[:, None]) &
                                                    valid[:, None], axis=2)
                allowed &= coincident_after <= coincident_before[:, None]
                after[~allowed] = np.inf
                row = np.arange(len(ids))
                if constrained:
                    old_failure = (old_len > scale_s) & valid
                    new_failure = (lengths > scale_s) & valid[:, None]
                    short = rest_local <= scale_s
                    # A new move must improve the tolerance-constrained geometry.
                    # On initially long edges, preserve the original equal-length goal.
                    short_gain = (old_failure & short).sum(axis=1)[:, None] - (
                        new_failure & short[:, None]).sum(axis=2)
                    net_gain = old_failure.sum(axis=1)[:, None] - new_failure.sum(axis=2)
                    geometric_gain = before[:, None] - after
                    allowed &= (net_gain >= 0) & (short_gain >= 0)
                    allowed &= (short_gain > 0) | (geometric_gain > tolerance)
                    appearance_mask(allowed, ids, candidates, coverage[ids], source, target,
                                    local_band=local_appearance_band)
                    short_gain = np.where(allowed, short_gain, -1)
                    order = np.lexsort((after, -short_gain), axis=1)
                    best = order[:, 0]
                    gain = short_gain[row, best] * (1 + tolerance) + 1
                    gain = np.where(allowed[row, best], gain, -1.0)
                else:
                    best = after.argmin(axis=1)
                    gain = before - after[row, best]
                selected = candidates[row, best]
                for k in np.argsort(-gain, kind="stable"):
                    if gain[k] <= tolerance:
                        break
                    if occupancy[old[k]] > 1 or (relocate and occupancy[selected[k]] == 0):
                        p[ids[k]] = selected[k]
                        occupancy[old[k]] -= 1
                        occupancy[selected[k]] += 1
                        updates += 1
        if not updates:
            break
    assert np.array_equal(p[fixed], coverage[fixed])
    if relocate:
        assert np.count_nonzero(occupancy) >= np.count_nonzero(start_occupancy)
    else:
        assert np.all(occupancy[start_occupancy > 0] > 0)
    return p


def execute(job):
    pair, output, constrained, relocate = job
    source, target = pair
    for base in BASES:
        key = stem(base, source, target)
        file = output / (key + ".json")
        if file.exists():
            continue
        prior = read(COVERAGE / "results" / (key + ".json"))
        status = prior["status"]
        record = dict(base=base, source=source, target=target, status=status)
        if status == "ok":
            native, smooth, coverage, fixed = maps(base, source, target)
            refined = refine(source, target, native, smooth, coverage, fixed, constrained, relocate)
            measured = stats(refined, source, target)
            assert measured["coincident_edges"] <= prior["refined"]["coincident_edges"]
            if constrained:
                assert measured["cont"] + 1e-12 >= prior["refined"]["cont"]
            else:
                assert measured["relative_edge_length_rmse"] <= prior["refined"]["relative_edge_length_rmse"] + 1e-12
            assert measured["cov"] >= prior["refined"]["cov"]
            out = file.with_suffix(".npy")
            with out.with_suffix(".tmp").open("wb") as stream:
                np.save(stream, refined, allow_pickle=False)
            out.with_suffix(".tmp").replace(out)
            record.update(native=prior["native"], coverage=prior["refined"], refined=measured,
                          changed=int(np.count_nonzero(refined != coverage)))
        else:
            record["reason"] = prior["reason"]
        tmp = file.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, allow_nan=False), encoding="utf8")
        tmp.replace(file)
    return [read(output / (stem(base, source, target) + ".json"))["status"] for base in BASES]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--constrained", action="store_true")
    parser.add_argument("--relocate-singletons", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    config = parser.parse_args()
    if config.relocate_singletons and not config.constrained:
        parser.error("Singleton relocation requires --constrained")
    config.output.mkdir(parents=True, exist_ok=True)
    pairs = read(ARCHIVE / "pairs.json")
    tally = Counter()
    with ProcessPoolExecutor(max_workers=config.workers) as pool:
        jobs = [(pair, config.output, config.constrained, config.relocate_singletons) for pair in pairs]
        for count, result in enumerate(pool.map(execute, jobs, chunksize=3), 1):
            tally.update(result)
            if count % 25 == 0 or count == len(pairs):
                print(count, len(pairs), dict(tally), flush=True)
