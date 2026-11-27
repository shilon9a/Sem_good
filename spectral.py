import torch
import numpy as np
from .geometry import mesh,graph
from .visual import mutual_keypoints
def tensor(x, dtype=torch.float64):
    return torch.as_tensor(x, device="cuda", dtype=dtype)

def nearest(q, x, k=1):
    out = []
    for a in q.split(256):
        dist = torch.cdist(a, x)
        out.append(dist.topk(k, largest=False).indices)
    return torch.cat(out)
def squared_edge_scale(values, edges):
    return (values[edges[:, 0]] - values[edges[:, 1]]).square().sum(1).mean().clamp_min(1e-15)

def refine(source,target,mapping, free, candidates, source_basis, embedded, xyz, adj, degree):
    """Minimize spectral mismatch plus mesh-edge Dirichlet energy by color sweeps."""
    result = mapping.clone()
    source_edges, _ = (mesh(source)[1],None)
    _, colors = (None,graph(target)[2])
    source_edges = torch.as_tensor(source_edges, device=xyz.device)
    spectral_scale = squared_edge_scale(source_basis, source_edges)
    geometry_scale = squared_edge_scale(xyz, source_edges)
    free_ids = torch.where(free)[0]
    lookup = torch.full_like(result, -1)
    lookup[free_ids] = torch.arange(len(free_ids), device=xyz.device)
    unary = torch.empty(candidates.shape, dtype=xyz.dtype, device=xyz.device)
    for start in range(0, len(unary), 1024):
        chunk = slice(start, start + 1024)
        error = source_basis[candidates[chunk]] - embedded[chunk, None]
        unary[chunk] = error.square().sum(-1) / spectral_scale
    groups = []
    for group in colors:
        vertices = torch.as_tensor(group, device=xyz.device)
        vertices = vertices[free[vertices] & (degree[vertices] > 0)]
        if vertices.numel():
            rows = lookup[vertices]
            groups.append((vertices, candidates[rows], unary[rows]))
    pos = xyz[result]
    for _ in range(10):
        for vertices, options, spectral_cost in groups:
            mean = torch.sparse.mm(adj, pos)[vertices] / degree[vertices, None]
            geometry_cost = (xyz[options] - mean[:, None]).square().sum(-1) / geometry_scale
            best = (spectral_cost + geometry_cost).argmin(dim=1, keepdim=True)
            selected = options.gather(1, best).ravel()
            result[vertices] = selected
            pos[vertices] = xyz[selected]
    if not torch.equal(result[~free], mapping[~free]):
        raise RuntimeError("Refinement modified fixed vertices")
    return result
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
def propose(source,target,e1, e2, area_t, fit_t, fit_s, dense_t, dense_s, initial_c):
    xyz, area_s = tensor(source.mesh_vertices),tensor(source.area)
    s_edges = torch.as_tensor(mesh(source)[1],device=e1.device)
    t_edges = torch.as_tensor(mesh(target)[1],device=e1.device)
    fit_t = torch.as_tensor(fit_t, device=e2.device)
    fit_s = torch.as_tensor(fit_s, device=e1.device)
    xyz = xyz - (area_s @ xyz / area_s.sum())
    sl, sr = s_edges.T
    tl, tr = t_edges.T
    geometric_scale = (xyz[sl] - xyz[sr]).square().sum(-1).mean().sqrt().clamp_min(1e-12)
    target_xyz = tensor(target.mesh_vertices)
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
        current = nearest(query, index).ravel()
        if step != 5:
            rank += 5
            left = gram[:rank, :rank]
            smoothing = laplace[:rank, :rank]
            smoothing = smoothing * (left.trace() / smoothing.trace().clamp_min(1e-15))
            rhs = weighted_t[:, :rank].T @ s[current, :rank] + anchor_rhs[:rank, :rank]
            source_coordinates = torch.linalg.solve(source_gram[:rank, :rank], source_rhs[:rank])
            transform = solve(left, smoothing, rhs, source_coordinates)
    return current.cpu().numpy()

class _Backend:
    tensor = staticmethod(tensor)

def propagate(source,target,anchors,guidance):
    """anchors = (dense observation IDs, dense template IDs, interior observation IDs, interior template IDs)."""
    av,ac,iv,ic=anchors
    sv,sc,_,_=mutual_keypoints(_Backend,source,target)
    e1,e2,area=tensor(source.basis),tensor(target.basis),tensor(target.area)
    k = min(30, len(sv) // 2)
    assert k + 25 <= min(e1.shape[1], e2.shape[1])
    C = torch.linalg.pinv(e2[torch.as_tensor(sv, device="cuda"), :k]) @ e1[torch.as_tensor(sc, device="cuda"), :k]
    raw = propose(source,target,e1,e2,area,sv,sc,iv,ic,C) if guidance else None
    p2p = nearest(e2[:, :k] @ C, e1[:, :k]).ravel()
    av_t = torch.as_tensor(av, device="cuda")
    ac_t = torch.as_tensor(ac, device="cuda")
    p2p[av_t] = ac_t
    iv = torch.as_tensor(iv, device="cuda", dtype=torch.long)
    ic = torch.as_tensor(ic, device="cuda", dtype=torch.long)
    xyz1 = tensor(source.mesh_vertices)
    candidates = nearest(xyz1[p2p], xyz1, k=50)
    free = torch.ones(len(p2p), device="cuda", dtype=torch.bool)
    free[iv] = False
    ids = candidates[free]
    for _ in range(5):
        k = C.shape[1]
        d = ((e1[ids, :k] - (e2[free, :k] @ C)[:, None, :]) ** 2).sum(-1)
        p2p[free] = ids.gather(1, d.argmin(1)[:, None]).ravel()
        p2p[iv] = ic
        k += 5
        C = e2[:, :k].T @ (area[:, None] * e1[p2p, :k])
    k = C.shape[1]
    d = ((e1[ids, :k] - (e2[free, :k] @ C)[:, None, :]) ** 2).sum(-1)
    p2p[free] = ids.gather(1, d.argmin(1)[:, None]).ravel()
    p2p[iv] = ic
    tris = target.faces
    rr = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2], tris[:, 1], tris[:, 2], tris[:, 0]])
    cc = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0], tris[:, 0], tris[:, 1], tris[:, 2]])
    adj = torch.sparse_coo_tensor(torch.as_tensor(np.stack((rr, cc)), device="cuda"), torch.ones(len(rr), device="cuda", dtype=torch.float64), (len(p2p), len(p2p))).coalesce()
    degree = torch.sparse.sum(adj, dim=1).to_dense()
    smooth = refine(source,target,p2p,free,ids,e1[:,:k],e2[free,:k] @ C,xyz1,adj,degree)
    pos = xyz1[p2p]
    for _ in range(10):
        avg = torch.sparse.mm(adj, pos) / degree[:, None]
        pos[free] = avg[free]
        pos[iv] = xyz1[ic]
    p2p[free] = nearest(pos[free], xyz1).ravel()
    p2p[iv] = ic
    return p2p.cpu().numpy(),smooth.cpu().numpy(),raw
