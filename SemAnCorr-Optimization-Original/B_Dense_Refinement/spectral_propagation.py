"""Prototype a Dirichlet-regularized solver inside every ZoomOut rank update."""

import argparse
import inspect
import json
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from audit import ARCHIVE, BASES, ROOT, descriptors, mapping_file, mesh, read, stem
from repair import stats

sys.path.insert(0, str(ARCHIVE))
import run_full as benchmark
from run_full import local_pair, torch

OUTPUT = ROOT / "spectral_propagation"
METRICS = ("sacc", "cont", "cov", "gcs")


def solve(gram, laplace, rhs, coords):
    """Solve G C + L C Q Q.T = H using the three-dimensional coordinate subspace."""
    axes, sigma, _ = torch.linalg.svd(coords, full_matrices=True)
    rotated = rhs @ axes
    default = torch.linalg.solve(gram, rotated)
    scale = sigma.square() / sigma[0].square().clamp_min(1e-15)
    systems = gram[None] + scale[:, None, None] * laplace[None]
    default[:, :len(sigma)] = torch.linalg.solve(
        systems, rotated[:, :len(sigma)].T.unsqueeze(-1)
    ).squeeze(-1).T
    return default @ axes.T


def project_coverage(data, query, incumbent, regions):
    """Reserve a distinct representative for each occupied template vertex."""
    device = data.device
    sr = torch.as_tensor(regions, device=device)
    current = torch.as_tensor(incumbent, device=device)
    required = np.unique(incumbent)
    index = np.full(len(regions), -1, dtype=int)
    index[required] = np.arange(len(required))
    all_options, all_costs = [], []
    for i in range(0, len(query), 256):
        sel = slice(i, i + 256)
        q = query[sel]
        old = current[sel]
        distance = torch.cdist(q, data).square()
        distance.masked_fill_(sr[old, None] != sr[None], torch.inf)
        cost, options = distance.topk(min(32, len(data)), largest=False)
        old_cost = distance[torch.arange(len(q), device=device), old]
        old_cost = old_cost.masked_fill_((options == old[:, None]).any(1), torch.inf)
        all_options.append(torch.cat((options, old[:, None]), dim=1).cpu().numpy())
        all_costs.append(torch.cat((cost, old_cost[:, None]), dim=1).cpu().numpy())
    options = np.concatenate(all_options)
    costs = np.concatenate(all_costs)
    rows = np.arange(len(incumbent))
    best = costs.argmin(1)
    region_only = options[rows, best]
    choice = region_only.copy()
    relative_cost = costs - costs[rows, best, None]
    compatible = (index[options] >= 0) & np.isfinite(relative_cost)
    target, candidate = np.nonzero(compatible)
    identities = index[options[target, candidate]]
    # Subtracting each vertex's cheapest cost gives the exact cost of making it a representative.
    assignment = coo_matrix((
        relative_cost[target, candidate].astype(np.float64) + 1e-8, (identities, target),
    ), shape=(len(required), len(incumbent))).tocsr()
    support, representative = min_weight_full_bipartite_matching(assignment)
    choice[representative] = required[support]
    assert np.isin(required, choice).all()
    assert np.array_equal(regions[choice], regions[incumbent])
    return region_only, choice


def propose(gpu, e1, e2, area_t, fit_t, fit_s, dense_t, dense_s, initial_c):
    xyz, _, area_s = benchmark.gpu_inputs(benchmark.SOURCE)
    sname = benchmark.Path(benchmark.SOURCE).stem
    tname = benchmark.Path(benchmark.TARGET).stem
    s_edges = torch.as_tensor(mesh(sname)[1], device=e1.device)
    t_edges = torch.as_tensor(mesh(tname)[1], device=e2.device)
    fit_t = torch.as_tensor(fit_t, device=e2.device)
    fit_s = torch.as_tensor(fit_s, device=e1.device)
    xyz = xyz - (area_s @ xyz / area_s.sum())
    sl, sr = s_edges.T
    tl, tr = t_edges.T
    geometric_scale = (xyz[sl] - xyz[sr]).square().sum(-1).mean().sqrt().clamp_min(1e-12)
    target_xyz, _, _ = benchmark.gpu_inputs(benchmark.TARGET)
    rest = (target_xyz[tl] - target_xyz[tr]).norm(dim=-1)
    weights = torch.clamp(2 * rest.mean() / rest.clamp_min(1e-15), max=1)

    dim = initial_c.shape[0] + 25
    s, t = e1[:, :dim], e2[:, :dim]
    source_gram = s.T @ (area_s[:, None] * s)
    source_rhs = s.T @ (area_s[:, None] * xyz)
    phi_diff = t[tl] - t[tr]
    laplace = phi_diff.T @ (weights[:, None] * phi_diff)
    fit_weight = area_t.sum() / len(fit_t)
    weighted_t = area_t[:, None] * t
    gram = t.T @ weighted_t + fit_weight * (t[fit_t].T @ t[fit_t])
    anchor_rhs = fit_weight * (t[fit_t].T @ s[fit_s])

    transform = initial_c.clone()
    for step in range(6):
        rank = transform.shape[0]
        s_r, t_r = s[:, :rank], t[:, :rank]
        q = torch.linalg.solve(source_gram[:rank, :rank], source_rhs[:rank])
        embedded = t_r @ transform
        projected = embedded @ q
        # Two equal squared position terms at dense anchor vertices.
        projected[dense_t] = (projected[dense_t] + xyz[dense_s]) / 2
        spectral_scale = (s_r[sl] - s_r[sr]).square().sum(-1).mean().sqrt().clamp_min(1e-12)
        index = torch.cat((s_r / spectral_scale, xyz / geometric_scale), dim=1).float()
        query = torch.cat((embedded / spectral_scale, projected / geometric_scale), dim=1).float()
        current = gpu.nearest(query, index).ravel()
        if step != 5:
            rank += 5
            left = gram[:rank, :rank]
            smoothing = laplace[:rank, :rank]
            smoothing = smoothing * (left.trace() / smoothing.trace().clamp_min(1e-15))
            rhs = weighted_t[:, :rank].T @ s[current, :rank] + anchor_rhs[:rank, :rank]
            source_coordinates = torch.linalg.solve(source_gram[:rank, :rank], source_rhs[:rank])
            transform = solve(left, smoothing, rhs, source_coordinates)
    coverage = None
    if gpu.projection_reference is not None:
        coverage = project_coverage(index, query, gpu.projection_reference, descriptors(sname)[0])
    return current.cpu().numpy(), coverage


def install(cache_pair_inputs=True):
    local_pair.SNAPSHOT = ARCHIVE / "snapshot"
    gpu = local_pair.gpu_helpers()
    stock = inspect.getsource(gpu.gpu_fm)
    marker = "    ids = candidates[free]\n"
    assert stock.count(marker) == 1
    stock = stock.replace(marker, marker + """
    propagated = spectral_candidate(e1, e2, area, sv, sc, iv, ic, C)
""")
    tail = "    p2p[iv] = ic\n    return p2p.cpu().numpy()"
    assert stock.count(tail) == 1
    stock = stock.replace(tail, "    p2p[iv] = ic\n    return p2p.cpu().numpy(), propagated, sv, sc")
    gpu.spectral_candidate = lambda *args: propose(gpu, *args)
    exec(compile(stock, "<spectral_propagation>", "exec"), gpu.__dict__)
    if cache_pair_inputs:
        benchmark.install_pair_caches(gpu)


def evaluate(arm, source, target):
    benchmark.SOURCE = str(ARCHIVE / "inputs" / (source + ".npz"))
    benchmark.TARGET = str(ARCHIVE / "inputs" / (target + ".npz"))
    full_arm = "P+A+B" if arm == "P+A" else "P+B"
    key = stem(arm, source, target)
    reference = np.load(ROOT / "joint_fusion/results" / (key + ".npy"), allow_pickle=False)
    local_pair.gpu_helpers().projection_reference = reference
    (stock, (proposed, (region_only, protected)), sv, sc), _, fit = local_pair.run_pair(
        full_arm, benchmark.SOURCE, benchmark.TARGET, OUTPUT)
    with np.load(mapping_file(arm, source, target), allow_pickle=False) as archived:
        assert np.array_equal(stock, archived["native"]), "Stock replay differs from archived mapping"
        if arm == "P+A":
            assert np.array_equal(sv, archived["fit_target"]) and np.array_equal(sc, archived["fit_source"])
            assert all(np.array_equal(indices, archived[k]) for k, indices in fit.items())
        fixed = archived["fixed"]
    x, _, _, cutoff = mesh(source)
    _, edges, _, _ = mesh(target)
    pairs_before, pairs_proposed = reference[edges], proposed[edges]
    before = np.linalg.norm(x[pairs_before[:, 0]] - x[pairs_before[:, 1]], axis=1)
    after = np.linalg.norm(x[pairs_proposed[:, 0]] - x[pairs_proposed[:, 1]], axis=1)
    net = int((before > cutoff).sum() - (after > cutoff).sum())
    good_novel = (before > 2 * cutoff) & (after <= cutoff) & (pairs_proposed[:, 0] != pairs_proposed[:, 1])
    region_edges, covered_edges = region_only[edges], protected[edges]
    d_region = np.linalg.norm(x[region_edges[:, 0]] - x[region_edges[:, 1]], axis=1)
    d_cover = np.linalg.norm(x[covered_edges[:, 0]] - x[covered_edges[:, 1]], axis=1)
    additionally_broken = (d_region <= cutoff) & (d_cover > cutoff)
    reserve_changes = region_only != protected
    assert np.all(reserve_changes[edges[additionally_broken]].any(axis=1))
    np.save(OUTPUT / (key + ".npy"), proposed, allow_pickle=False)
    np.save(OUTPUT / (key + "_region.npy"), region_only, allow_pickle=False)
    np.save(OUTPUT / (key + "_coverage.npy"), protected, allow_pickle=False)
    results = {name: stats(mapping, source, target)
               for name, mapping in (("stock", stock), ("joint_fusion", reference), ("propagation", proposed),
                                     ("region_only", region_only), ("coverage_projected", protected))}
    return dict(key=key, scores={name: {k: row[k] for k in METRICS} for name, row in results.items()},
                stock_replay_verified=True, sparse_fit_count=len(sv),
                changed_dense_pins=int(np.count_nonzero(proposed[fixed] != stock[fixed])),
                net_continuous_edges_over_previous=net, novel_noncoincident_strong_jumps=int(good_novel.sum()),
                reserve_assignments=int(reserve_changes.sum()),
                reserve_continuity_losses=int(additionally_broken.sum()),
                reserve_continuity_gains=int(((d_region > cutoff) & (d_cover <= cutoff)).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", action="append")
    options = parser.parse_args()
    RESULTS = read(ROOT / "cases.json")
    OUTPUT.mkdir(exist_ok=True)
    install()
    records = []
    for row in RESULTS:
        _, source, target = row["case"].split("__")
        if options.category and source.rsplit("_", 1)[0] not in options.category:
            continue
        for arm in BASES:
            record = evaluate(arm, source, target)
            records.append(record)
            print(json.dumps(record), flush=True)
    filename = "probe_partial.json" if options.category else "probe.json"
    (OUTPUT / filename).write_text(json.dumps(records, indent=2), encoding="utf8")
