"""Spread an upstream spectral map using local rigidity before mesh projection."""

import json

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

from scipy.spatial import cKDTree

from audit import ROOT, descriptors, mesh, read
from coverage_assignment import METRICS, OUTPUT as ASSIGNMENT, improve
from repair import stats, tree


SPECTRAL = ROOT / "spectral_propagation"
OUTPUT = ROOT / "arap_spread"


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


def inspect_case(row):
    key = row["key"]
    _, source, target = key.split("__")
    sx, _, _, cutoff = mesh(source)
    _, edges, _, _ = mesh(target)
    prior = np.load(ASSIGNMENT / "results" / (key + ".npy"), allow_pickle=False)
    raw = np.load(SPECTRAL / (key + ".npy"), allow_pickle=False)
    positions, energy = warped_surface(source, target, raw)
    direct = tree(source).query(positions, k=1)[1]
    no_hint, _ = improve(source, target, prior, None, accelerated=True)
    raw_hint, _ = improve(source, target, prior, raw[:, None], accelerated=True)
    # The two passes have the same starting support, sweeps and acceptance rules.
    guided, _ = improve(source, target, prior, np.column_stack((raw, direct)), accelerated=True)
    regional, restarted = regional_restart(source, target, prior, raw, positions)

    def edges_cont(points):
        endpoints = points[edges]
        length = np.linalg.norm(sx[endpoints[:, 0]] - sx[endpoints[:, 1]], axis=1)
        return length, endpoints[:, 0] == endpoints[:, 1]

    initial_length, _ = edges_cont(prior)
    dynamic = {}
    for label, mapping in (("start", prior), ("raw", raw), ("rigid_projection", direct),
                           ("local_control", no_hint), ("raw_guided", raw_hint), ("rigid_guided", guided),
                           ("rigid_region", regional), ("rigid_restart", restarted)):
        measured = stats(mapping, source, target)
        length, coincident = edges_cont(mapping)
        local = initial_length > 2 * cutoff
        recovered = int(np.count_nonzero(local & (length <= cutoff) & ~coincident))
        dynamic[label] = {k: measured[k] for k in METRICS} | dict(
            recovered_strong_to_distinct=recovered, coincident_edges=measured["coincident_edges"])
        if label != "start":
            np.save(OUTPUT / (key + "_" + label + ".npy"), mapping, allow_pickle=False)
    return dict(key=key, results=dynamic, energy=energy)


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True)
    records = []
    for row in read(SPECTRAL / "probe.json"):
        entry = inspect_case(row)
        records.append(entry)
        print(json.dumps(entry), flush=True)
    (OUTPUT / "probe.json").write_text(json.dumps(records, indent=2), encoding="utf8")
