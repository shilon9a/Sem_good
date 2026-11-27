"""Evaluate local coverage refinement on the frozen full SemAnCorr manifests."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np

from diagnose import BASES, PREVIOUS, ROOT, mapping_file, mesh, read, stem


@lru_cache(maxsize=12)
def graph(name):
    xyz, edges, _, _ = mesh(name)
    neighbors = [[] for _ in xyz]
    for a, b in edges:
        neighbors[a].append(b)
        neighbors[b].append(a)
    degree = np.array([len(row) for row in neighbors])
    padded = np.full((len(xyz), max(degree)), -1, dtype=np.int64)
    colors = np.full(len(xyz), -1, dtype=np.int64)
    for i, row in enumerate(neighbors):
        padded[i, :len(row)] = row
        used = set(colors[row])
        colors[i] = next(c for c in range(len(row) + 1) if c not in used)
    return padded, degree, tuple(np.flatnonzero(colors == c) for c in range(colors.max() + 1))


def refine(native, fixed, source, target):
    source_xyz, _, _, twice_source_edge = mesh(source)
    target_xyz, _, _, twice_target_edge = mesh(target)
    source_nbr, source_degree, _ = graph(source)
    target_nbr, target_degree, colors = graph(target)
    p2p = native.copy()
    movable = np.ones(len(native), dtype=bool)
    movable[fixed] = False
    counts = np.bincount(p2p, minlength=len(source_xyz))
    before = counts.copy()
    rest_scale = twice_source_edge / twice_target_edge
    rest = np.linalg.norm(target_xyz[:, None] - target_xyz[target_nbr], axis=2) * rest_scale
    rounds, moves = 0, 0
    while True:
        round_moves = 0
        for color in colors:
            selected = color[movable[color] & (counts[p2p[color]] > 1) & (target_degree[color] > 0)]
            proposals = []
            for start in range(0, len(selected), 192):
                ids = selected[start:start + 192]
                old = p2p[ids]
                options = source_nbr[old, :source_degree[old].max()]
                possible = (options >= 0) & (counts[options] == 0)
                if not possible.any():
                    continue
                border = target_nbr[ids, :target_degree[ids].max()]
                valid = border >= 0
                reference = rest[ids, :border.shape[1]]
                neighbor_pos = source_xyz[p2p[border]]
                original_len = np.linalg.norm(source_xyz[old, None] - neighbor_pos, axis=2)
                baseline = np.sum(np.where(valid, (original_len - reference) ** 2, 0), axis=1)
                oi, ci = np.nonzero(possible)
                new = options[oi, ci]
                lengths = np.linalg.norm(source_xyz[new, None] - neighbor_pos[oi], axis=2)
                altered = np.sum(np.where(valid[oi], (lengths - reference[oi]) ** 2, 0), axis=1)
                gain = baseline[oi] - altered
                keep = gain > 1e-12 * rest_scale ** 2
                proposals.extend(zip(gain[keep], ids[oi[keep]], old[oi[keep]], new[keep], strict=True))
            for _, i, old, new in sorted(proposals, key=lambda x: (-x[0], x[1], x[3])):
                if p2p[i] == old and counts[old] > 1 and counts[new] == 0:
                    p2p[i] = new
                    counts[old] -= 1
                    counts[new] += 1
                    round_moves += 1
        if not round_moves:
            break
        moves += round_moves
        rounds += 1
    assert np.array_equal(native[fixed], p2p[fixed])
    assert np.all(counts[before > 0] > 0)
    assert np.count_nonzero(counts) == np.count_nonzero(before) + moves
    assert moves == np.count_nonzero(p2p != native)
    return p2p, moves, rounds


def stats(p2p, source, target):
    xyz, _, labels, threshold = mesh(source)
    target_xyz, edges, target_labels, target_threshold = mesh(target)
    ends = p2p[edges]
    distance = np.linalg.norm(xyz[ends[:, 0]] - xyz[ends[:, 1]], axis=1)
    rest = np.linalg.norm(target_xyz[edges[:, 0]] - target_xyz[edges[:, 1]], axis=1)
    rest *= threshold / target_threshold
    covered = len(np.unique(p2p))
    cont = float(np.mean(distance <= threshold))
    cov = covered / len(xyz)
    return dict(sacc=100 * float(np.mean(labels[p2p] == target_labels)), cont=cont, cov=cov,
                gcs=2 * cont * cov / (cont + cov), covered=covered,
                coincident_edges=int(np.count_nonzero(ends[:, 0] == ends[:, 1])),
                relative_edge_length_rmse=float(np.sqrt(np.mean((distance - rest) ** 2)) / (threshold / 2)),
                cross_label_edges=int(np.count_nonzero(labels[ends[:, 0]] != labels[ends[:, 1]])))


def run_pair(pair):
    source, target = pair
    returned = {}
    output = ROOT / "results"
    for base in BASES:
        key = stem(base, source, target)
        out = output / (key + ".json")
        if out.exists():
            returned[base] = read(out)["status"]
            continue
        old = read(PREVIOUS / "results" / (key + ".json"))
        record = dict(source=source, target=target, base=base, status=old["status"])
        if old["status"] == "ok":
            start = time.perf_counter()
            with np.load(mapping_file(base, source, target), allow_pickle=False) as data:
                native, fixed = data["native"], data["fixed"]
            new, moves, rounds = refine(native, fixed, source, target)
            initial, refined = stats(native, source, target), stats(new, source, target)
            for metric in ("sacc", "cont", "cov", "gcs"):
                assert np.isclose(initial[metric], old["scores"][base][metric], rtol=0, atol=1e-12)
            assert refined["relative_edge_length_rmse"] <= initial["relative_edge_length_rmse"] + 1e-12
            assert refined["covered"] - initial["covered"] == moves
            file = out.with_suffix(".npy")
            with file.with_suffix(".tmp").open("wb") as stream:
                np.save(stream, new, allow_pickle=False)
            file.with_suffix(".tmp").replace(file)
            record.update(native=initial, refined=refined, moves=moves, rounds=rounds,
                          changed_label=int(np.count_nonzero(mesh(source)[2][native] != mesh(source)[2][new])),
                          seconds=time.perf_counter() - start)
        else:
            record["reason"] = old.get("error", ", ".join(old.get("missing", [])))
        tmp = out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        tmp.replace(out)
        returned[base] = record["status"]
    return returned


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    pairs = read(PREVIOUS / "pairs.json")
    (ROOT / "results").mkdir(exist_ok=True)
    tally = Counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for n, returned in enumerate(pool.map(run_pair, pairs, chunksize=4), 1):
            tally.update(returned.values())
            if n % 25 == 0 or n == len(pairs):
                print(n, len(pairs), dict(tally), flush=True)


if __name__ == "__main__":
    main()
