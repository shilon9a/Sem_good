"""Repair disconnected pockets of the dense map as coherent patches."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from audit import ARCHIVE, BASES, ROOT, descriptors, graph, maps, mesh, read, stem
from repair import dense, stats, tree


def rigid_projection(reference, destination, patch):
    source_center, target_center = reference.mean(axis=0), destination.mean(axis=0)
    left, _, right = np.linalg.svd((reference - source_center).T @ (destination - target_center))
    direction = np.ones(3)
    direction[-1] = np.linalg.det(left @ right)
    rotation = (left * direction) @ right
    return (patch - source_center) @ rotation + target_center


def refine(source, target, start, fixed):
    sx, _, _, cutoff = mesh(source)
    tx, edges, _, target_cutoff = mesh(target)
    tx = tx * (cutoff / target_cutoff)
    tr, _ = descriptors(target)
    sr, _ = descriptors(source)
    src_dino, sv = dense(source)
    tgt_dino, tv = dense(target)
    source_tree = tree(source)
    left, right = edges.T
    rest = np.linalg.norm(tx[left] - tx[right], axis=1)
    baseline_length = np.linalg.norm(sx[start[left]] - sx[start[right]], axis=1)
    locally_consistent = (baseline_length <= np.maximum(cutoff, 2 * rest)) & (tr[left] == tr[right])
    links = edges[locally_consistent]
    num, component = connected_components(
        csr_matrix((np.ones(len(links), dtype=np.uint8), (links[:, 0], links[:, 1])),
                   shape=(len(tx), len(tx))), directed=False)
    count = np.bincount(component, minlength=num)
    pinned = np.zeros(num, dtype=bool)
    pinned[component[fixed]] = True
    crossing = ((component[left] != component[right]) & (baseline_length > cutoff) & (rest <= cutoff))
    candidates = np.flatnonzero(~pinned & (count >= 2) & (count <= len(tx) // 40))
    candidate_set = set(candidates)
    crossing_by_component = {c: [] for c in candidates}
    for i, (a, b) in zip(np.flatnonzero(crossing), component[edges[crossing]], strict=True):
        if a in candidate_set:
            crossing_by_component[a].append(i)
        if b in candidate_set:
            crossing_by_component[b].append(i)
    incidence = [[] for _ in tx]
    for idx, (a, b) in enumerate(edges):
        incidence[a].append(idx)
        incidence[b].append(idx)
    neighbor, _, _ = graph(target)
    by_component = np.argsort(component, kind="stable")
    offsets = np.r_[0, np.cumsum(count)]
    mapping = start.copy()
    occupancy = np.bincount(mapping, minlength=len(sx))
    accepted = 0
    for c in sorted(candidates, key=lambda c: (-len(crossing_by_component[c]), c)):
        if not crossing_by_component[c]:
            break
        ids = by_component[offsets[c]:offsets[c + 1]]
        affected = np.unique([e for v in ids for e in incidence[v]])
        edge_vertices = edges[affected]
        outside = np.unique(edge_vertices[component[edge_vertices] != c])
        anchors = outside[(tr[outside] == tr[ids[0]]) & (count[component[outside]] > count[c])]
        if len(anchors) < 3:
            continue
        # Fit to adjacent, larger coherent pieces, rather than averaging map positions across the seam.
        piece = Counter(component[anchors]).most_common(1)[0][0]
        anchors = anchors[component[anchors] == piece]
        if len(anchors) < 3:
            continue
        support = np.unique(neighbor[anchors])
        support = np.unique(np.r_[anchors, support[(support >= 0) & (component[support] == piece)]])
        old = mapping[ids].copy()
        local = np.full(len(tx), -1, dtype=np.int32)
        local[ids] = np.arange(len(ids))
        edit = local[edge_vertices] >= 0
        mapped = mapping[edge_vertices]
        distance = np.linalg.norm(sx[mapped[:, 0]] - sx[mapped[:, 1]], axis=1)
        old_failures = int(np.count_nonzero(distance > cutoff))
        if not old_failures:
            continue
        old_appearance = np.einsum("ij,ij->", tgt_dino[tv[ids]], src_dino[sv[old]])
        # A rigid reconstruction preserves the local domain shape before projection.
        # A translation of the current coherent image preserves its old internal geometry.
        rigid = rigid_projection(tx[support], sx[mapping[support]], tx[ids])
        translated = sx[old] + (rigid.mean(0) - sx[old].mean(0))
        best = None
        best_key = None
        for locations in (rigid, translated):
            projected = source_tree.query(locations, k=8)[1]
            consistent_region = sr[projected] == sr[old, None]
            if not consistent_region.any(axis=1).all():
                continue
            proposal = projected[np.arange(len(ids)), consistent_region.argmax(axis=1)]
            appearance = np.einsum("ij,ij->", tgt_dino[tv[ids]], src_dino[sv[proposal]])
            if appearance + 1e-6 * len(ids) < old_appearance:
                continue
            after = mapped.copy()
            after[edit] = proposal[local[edge_vertices[edit]]]
            length = np.linalg.norm(sx[after[:, 0]] - sx[after[:, 1]], axis=1)
            failures = int(np.count_nonzero(length > cutoff))
            if failures >= old_failures or np.count_nonzero(after[:, 0] == after[:, 1]) > np.count_nonzero(
                    mapped[:, 0] == mapped[:, 1]):
                continue
            updated = occupancy.copy()
            np.add.at(updated, old, -1)
            np.add.at(updated, proposal, 1)
            if np.count_nonzero(updated) < np.count_nonzero(occupancy):
                continue
            rank = (failures, np.sum((length - rest[affected]) ** 2))
            if best is None or rank < best_key:
                best, best_key = (proposal, updated), rank
        if best is not None:
            mapping[ids], occupancy = best
            accepted += 1
    assert np.array_equal(mapping[fixed], start[fixed])
    return mapping, accepted


def execute(job):
    source, target, inputs, outputs = job
    result = []
    for arm in BASES:
        key = stem(arm, source, target)
        path = outputs / (key + ".json")
        if path.exists():
            result.append(read(path)["status"])
            continue
        data = read(inputs / (key + ".json"))
        if data["status"] == "ok":
            start = np.load(inputs / (key + ".npy"), allow_pickle=False)
            *_, fixed = maps(arm, source, target)
            end, accepted = refine(source, target, start, fixed)
            evaluation = stats(end, source, target)
            assert all(evaluation[k] + 1e-12 >= data["refined"][k] for k in ("cont", "cov"))
            assert evaluation["coincident_edges"] <= data["refined"]["coincident_edges"]
            with path.with_suffix(".tmp").open("wb") as stream:
                np.save(stream, end, allow_pickle=False)
            path.with_suffix(".tmp").replace(path.with_suffix(".npy"))
            data.update(coverage=data["refined"], refined=evaluation, accepted_patches=accepted,
                        changed=int(np.count_nonzero(start != end)))
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, allow_nan=False), encoding="utf8")
        tmp.replace(path)
        result.append(data["status"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    jobs = [(source, target, options.inputs, options.output)
            for source, target in read(ARCHIVE / "pairs.json")]
    total = Counter()
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        for number, row in enumerate(pool.map(execute, jobs, chunksize=3), 1):
            total.update(row)
            if number % 25 == 0 or number == len(jobs):
                print(number, len(jobs), dict(total), flush=True)
