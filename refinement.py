from collections import Counter
from functools import lru_cache
from time import perf_counter
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix, csr_matrix, diags, eye, hstack, vstack
from scipy.sparse.linalg import splu, spsolve
from scipy.sparse.csgraph import connected_components, breadth_first_order, maximum_flow, min_weight_full_bipartite_matching
from .geometry import mesh, graph, descriptors, dense, tree


def spread(native, fixed, source, target):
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


def rigid_projection(reference, destination, patch):
    source_center, target_center = reference.mean(axis=0), destination.mean(axis=0)
    left, _, right = np.linalg.svd((reference - source_center).T @ (destination - target_center))
    direction = np.ones(3)
    direction[-1] = np.linalg.det(left @ right)
    rotation = (left * direction) @ right
    return (patch - source_center) @ rotation + target_center

def patch(source, target, start, fixed):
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


def unsupported_pins(source, target, mapping, fixed):
    sx, _, _, s_limit = mesh(source)
    tx, _, _, t_limit = mesh(target)
    tr, _ = descriptors(target)
    neighbors, _, _ = graph(target)
    candidates = neighbors[fixed]
    comparable = (candidates >= 0) & (tr[candidates] == tr[fixed, None])
    original = np.linalg.norm(tx[fixed, None] - tx[candidates], axis=2)
    mapped = np.linalg.norm(sx[mapping[fixed, None]] - sx[mapping[candidates]], axis=2)
    short = comparable & (original <= t_limit)
    incompatible = short & (mapped > 2 * s_limit)
    supported = short & (mapped <= s_limit)
    # Retain a dense pin unless at least two independent short links contradict it
    # and the number of strong violations exceeds the number of compatible links.
    n_bad = incompatible.sum(axis=1)
    n_good = supported.sum(axis=1)
    return fixed[(n_bad >= 2) & (n_bad > n_good)]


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


def pullback(reference, edges, guidance, data_confidence, iterations=12):
    """Solve a screened ARAP energy with proper rotations, then fixed rotations."""
    left, right = edges.T
    vectors = reference[left] - reference[right]
    lengths = np.linalg.norm(vectors, axis=1)
    limit = 2 * lengths.mean()
    w = np.minimum(1.0, limit / np.maximum(lengths, 1e-15))
    all_i, all_j = np.r_[left, right], np.r_[right, left]
    adjacency = coo_matrix((np.tile(w, 2), (all_i, all_j)),
                           shape=(len(reference), len(reference))).tocsr()
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    data = np.maximum(degree, 1) * data_confidence
    factor = splu((diags(degree + data) - adjacency).tocsc())

    def local(deformed):
        delta = deformed[left] - deformed[right]
        products = np.einsum("ei,ej,e->eij", vectors, delta, w)
        cov = np.zeros((len(reference), 3, 3))
        np.add.at(cov, left, products)
        np.add.at(cov, right, products)
        u, _, vh = np.linalg.svd(cov)
        u[:, :, -1] *= np.linalg.det(u @ vh)[:, None]
        rot = u @ vh
        row = np.einsum("ei,eij->ej", vectors, rot[left])
        col = np.einsum("ei,eij->ej", vectors, rot[right])
        return row, col

    def energy(geometry, a, b):
        difference = geometry[left] - geometry[right]
        landmark = np.sum(data * np.sum((geometry - guidance) ** 2, axis=1))
        deformation = np.sum(w * np.sum((difference - a) ** 2 + (difference - b) ** 2, axis=1)) / 2
        return float(landmark + deformation)

    current = guidance.copy()
    first, second = local(current)
    trace = [energy(current, first, second)]
    for _ in range(iterations):
        combined = w[:, None] * (first + second) / 2
        rhs = data[:, None] * guidance
        np.add.at(rhs, left, combined)
        np.add.at(rhs, right, -combined)
        current = factor.solve(rhs)
        first, second = local(current)
        score = energy(current, first, second)
        assert score <= trace[-1] + 1e-10 * (1 + trace[-1])
        trace.append(score)
    return current, trace

def warped_surface(source, target, raw):
    sx, _, _, cutoff = mesh(source)
    tx, edges, _, t_cutoff = mesh(target)
    confidence = 1 / np.sqrt(np.bincount(raw, minlength=len(sx))[raw])
    return pullback(tx * (cutoff / t_cutoff), edges, sx[raw], confidence)

def regional_restart(source, target, prior, raw, positions):
    sx, _, _, _ = mesh(source)
    region, _ = descriptors(source)
    regional = prior.copy()
    for label in np.unique(region[prior]):
        domain = np.flatnonzero(region[prior] == label)
        pool = np.flatnonzero(region == label)
        regional[domain] = pool[cKDTree(sx[pool]).query(positions[domain])[1]]
    restarted, _ = improve(source, target, regional, np.column_stack((raw, prior)), accelerated=True)
    return regional, restarted


def commit_together(edges, initial, other, switch, positions, limit):
    moved = switch & (initial != other)
    if not moved.any():
        return initial.copy(), {"suggested_groups": 0, "accepted_groups": 0}
    sites = np.flatnonzero(moved)
    idx = np.full(len(moved), -1)
    idx[sites] = np.arange(len(sites))
    rel = idx[edges]
    links = rel[(rel >= 0).all(1)]
    graph = coo_matrix((np.ones(len(links)), (links[:, 0], links[:, 1])),
                       shape=(len(sites), len(sites))).tocsr()
    n, groups = connected_components(graph, directed=False)
    parent = np.full(len(moved), -1)
    parent[sites] = groups
    edge_group = parent[edges].max(1)
    affected = edge_group >= 0
    original = initial[edges[affected]]
    proposal = np.where(moved[edges[affected]], other[edges[affected]], original)
    edge_group = edge_group[affected]

    def edge_lengths(points):
        return np.linalg.norm(positions[points[:, 0]] - positions[points[:, 1]], axis=1)

    cont_delta = (edge_lengths(original) > limit).astype(int) - (edge_lengths(proposal) > limit)
    same_delta = (proposal[:, 0] == proposal[:, 1]).astype(int) - (original[:, 0] == original[:, 1])
    gains = np.bincount(edge_group, weights=cont_delta, minlength=n)
    duplicate = np.bincount(edge_group, weights=same_delta, minlength=n)
    increment = coo_matrix((
        np.r_[-np.ones(len(sites)), np.ones(len(sites))],
        (np.r_[initial[sites], other[sites]], np.tile(groups, 2)),
    ), shape=(len(positions), n)).tocsr()
    increment.eliminate_zeros()
    touched = np.flatnonzero(np.diff(increment.indptr))
    cap = np.bincount(initial, minlength=len(positions))[touched]
    # z_j <= occupancy_j. Because integer moves give integer occupancy, z_j
    # can be continuous on [0, 1] while its sum still bounds true support.
    m = len(touched)
    occupancy = hstack((-increment[touched], eye(m)), format="csr")
    inventory = coo_matrix(np.r_[np.zeros(n), -np.ones(m)][None, :])
    coincidence = coo_matrix(np.r_[duplicate, np.zeros(m)][None, :])
    constraints = LinearConstraint(
        vstack((occupancy, inventory, coincidence), format="csc"), -np.inf,
        np.r_[cap, -np.count_nonzero(cap), 0],
    )
    in_group = np.bincount(groups, minlength=n)
    objective = np.r_[-gains + in_group / (len(initial) + 1), np.zeros(m)]
    solution = milp(objective, integrality=np.r_[np.ones(n), np.zeros(m)],
                    bounds=Bounds(np.zeros(n + m), np.ones(n + m)), constraints=constraints,
                    options={"time_limit": 8})
    if solution.x is None:
        result, report = select_components(edges, initial, other, switch, positions, limit)
        return result, dict(report) | {"selection_optimal": False}
    selected = solution.x[:n] >= .5
    shifted = sites[selected[groups]]
    result = initial.copy()
    result[shifted] = other[shifted]
    report = dict(suggested_groups=n, accepted_groups=int(selected.sum()), changed=len(shifted),
                  net_cont_edges=int(gains[selected].sum()), coincident_delta=int(duplicate[selected].sum()),
                  coverage_delta=len(np.unique(result)) - len(np.unique(initial)),
                  selection_optimal=bool(solution.success))
    assert all(report[k] >= 0 for k in ("net_cont_edges", "coverage_delta"))
    assert report["coincident_delta"] <= 0
    return result, report


def edge_tables(initial, alternative, edges, xyz, cutoff):
    first, second = edges.T
    states = ((initial[first], initial[second]), (alternative[first], initial[second]),
              (initial[first], alternative[second]), (alternative[first], alternative[second]))
    failure = np.column_stack([np.linalg.norm(xyz[a] - xyz[b], axis=1) > cutoff for a, b in states])
    same = np.column_stack([a == b for a, b in states])
    return failure.astype(np.int8), same.astype(np.int8)

def solve(initial, alternative, edges, xyz, cutoff, time_limit=8.0):
    start_time = perf_counter()
    changed = np.flatnonzero(initial != alternative)
    n = len(changed)
    if not n:
        return initial.copy(), dict(mutable=0, terms=0, optimal=True, changed=0,
                                    net_cont_edges=0, upper_bound_edges=0.0, seconds=0.0)
    index = np.full(len(initial), -1)
    index[changed] = np.arange(n)
    affected = (index[edges] >= 0).any(1)
    edges = edges[affected]
    ui, vi = index[edges].T
    failures, coincident = edge_tables(initial, alternative, edges, xyz, cutoff)

    def joint(t):
        return t[:, 3] - t[:, 2] - t[:, 1] + t[:, 0]

    nonlinear = (ui >= 0) & (vi >= 0) & ((joint(failures) != 0) | (joint(coincident) != 0))
    inner_u, inner_v = ui[nonlinear], vi[nonlinear]
    k = len(inner_u)

    def encoded(table):
        row = np.zeros(n + k)
        for ids, state in ((ui, 1), (vi, 2)):
            exists = ids >= 0
            np.add.at(row, ids[exists], table[exists, state] - table[exists, 0])
        row[n:] = joint(table)[nonlinear]
        return row

    cost = encoded(failures)
    collapse = encoded(coincident)
    old_slots, new_slots = initial[changed], alternative[changed]
    slots, inverse = np.unique(np.r_[old_slots, new_slots], return_inverse=True)
    occupancy = np.bincount(initial, minlength=len(xyz))[slots]
    m = len(slots)
    step = np.arange(n)
    moves = coo_matrix((np.r_[np.ones(n), -np.ones(n)], (inverse, np.tile(step, 2))),
                       shape=(m, n)).tocsr()
    support = hstack((moves, csr_matrix((m, k)), eye(m)), format="csr")
    floor = csr_matrix(np.r_[np.zeros(n + k), -np.ones(m)][None, :])
    support = vstack((support, floor), format="csr")
    support_rhs = np.r_[occupancy, -np.count_nonzero(occupancy)]
    same_limit = csr_matrix(np.r_[collapse, np.zeros(m)][None, :])

    joint_id = np.arange(k)
    y = n + joint_id
    # For binary x_u,x_v, these inequalities force the continuous y=x_u*x_v.
    products = coo_matrix((
        np.tile([1, -1, 1, -1, 1, 1, -1], (k, 1)).ravel(),
        (np.column_stack((joint_id, joint_id, k + joint_id, k + joint_id, 2*k + joint_id,
                          2*k + joint_id, 2*k + joint_id)).ravel(),
         np.column_stack((y, inner_u, y, inner_v, inner_u, inner_v, y)).ravel()),
    ), shape=(3 * k, n + k + m))
    product_rhs = np.r_[np.zeros(2*k), np.ones(k)]
    lhs = vstack((support, same_limit, products), format="csc")
    rhs = np.r_[support_rhs, 0, product_rhs]
    objective = np.r_[cost, np.zeros(m)]
    objective[:n] += 1 / (n + 1)
    outcome = milp(objective, integrality=np.r_[np.ones(n), np.zeros(k + m)], bounds=Bounds(0, 1),
                   constraints=LinearConstraint(lhs, -np.inf, rhs),
                   options={"time_limit": time_limit, "mip_rel_gap": 0.0})
    edited = np.zeros(n, dtype=bool) if outcome.x is None else outcome.x[:n] >= .5
    result = initial.copy()
    result[changed[edited]] = alternative[changed[edited]]
    measured, same = edge_tables(result, result, edges, xyz, cutoff)
    gain = int(failures[:, 0].sum() - measured[:, 0].sum())
    valid = (gain >= 0 and len(np.unique(result)) >= len(np.unique(initial))
             and same[:, 0].sum() <= coincident[:, 0].sum())
    # At a time limit the solver can return an incumbent worse than the feasible all-zero choice.
    assert not outcome.success or valid
    discarded = not valid
    if discarded:
        edited[:] = False
        result = initial.copy()
        gain = 0
    bound = getattr(outcome, "mip_dual_bound", None)
    bound = float(-bound + n / (n + 1)) if bound is not None and np.isfinite(bound) else None
    return result, dict(mutable=n, terms=k, optimal=bool(outcome.success), changed=int(edited.sum()),
                        seconds=perf_counter() - start_time, net_cont_edges=gain,
                        upper_bound_edges=bound, discarded_incumbent=discarded,
                        model_rows=lhs.shape[0], model_columns=lhs.shape[1])


def fuse(source,target,initial,alternate,pins,commit):
    xyz, _, _, cutoff = mesh(source)
    observed, edges, _, target_cutoff = mesh(target)
    ls, _ = descriptors(source)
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
    return updated, info


def local_alternative(source,target,initial,alternative):
    sx, _, _, cutoff = mesh(source)
    tx, edges, _, target_cutoff = mesh(target)
    old = initial[edges]
    wrong = ((np.linalg.norm(sx[old[:, 0]] - sx[old[:, 1]], axis=1) > cutoff)
             & (np.linalg.norm(tx[edges[:, 0]] - tx[edges[:, 1]], axis=1) <= target_cutoff))
    core = np.zeros(len(initial), dtype=bool)
    core[edges[wrong].ravel()] = True
    activate = core.copy()
    activate[edges[core[edges].any(1)].ravel()] = True
    sr, _ = descriptors(source)
    return np.where(activate & (sr[initial] == sr[alternative]), alternative, initial)
