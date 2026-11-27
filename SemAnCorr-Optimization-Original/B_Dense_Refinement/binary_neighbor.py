"""Choose binary vertex alternatives under the actual continuity and coverage constraints."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, csr_matrix, eye, hstack, vstack

from arap_spread import OUTPUT as ARAP, regional_restart, warped_surface
from audit import ARCHIVE, BASES, ROOT, descriptors, mesh, read, stem
from connected_commit import commit_together
from coverage_assignment import METRICS
from joint_fusion import run_case
from landmark_refine import save
from repair import stats

START = ARAP / "results"
OUTPUT = ROOT / "binary_neighbor"


def edge_tables(initial, alternative, edges, xyz, cutoff):
    first, second = edges.T
    states = ((initial[first], initial[second]), (alternative[first], initial[second]),
              (initial[first], alternative[second]), (alternative[first], alternative[second]))
    failure = np.column_stack([np.linalg.norm(xyz[a] - xyz[b], axis=1) > cutoff for a, b in states])
    same = np.column_stack([a == b for a, b in states])
    return failure.astype(np.int8), same.astype(np.int8)


def solve(initial, alternative, edges, xyz, cutoff, time_limit=8.0, compact=False):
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
    if compact:
        from binary_occupancy import coverage_constraints

        support, support_rhs, m = coverage_constraints(initial, alternative[changed], changed, len(xyz), k)
    else:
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
    if compact:
        # If both nonzero coefficients prefer the same direction, choose the
        # corresponding endpoint of the feasible product interval.
        increasing = (cost[n:] >= 0) & (collapse[n:] >= 0)
        decreasing = (cost[n:] <= 0) & (collapse[n:] <= 0)
        required = np.r_[~increasing, ~increasing, ~decreasing]
        products = products.tocsr()[required]
        product_rhs = product_rhs[required]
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


def prepared_alternative(arm, source, target, initial):
    key = stem(arm, source, target)
    raw = np.load(ARAP / "raw" / (key + ".npy"), allow_pickle=False)
    positions, _ = warped_surface(source, target, raw)
    _, alternative = regional_restart(source, target, initial, raw, positions)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    if args.full:
        (OUTPUT / "results").mkdir(exist_ok=True)
        pairs = read(ARCHIVE / "pairs.json")
        total = Counter()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for count, statuses in enumerate(pool.map(batch, pairs, chunksize=2), 1):
                total.update(statuses)
                if count % 25 == 0 or count == len(pairs):
                    print(count, len(pairs), dict(total), flush=True)
        return
    rows = []
    for case in read(ROOT / "cases.json"):
        _, source, target = case["case"].split("__")
        for arm in BASES:
            key = stem(arm, source, target)
            initial = np.load(START / (key + ".npy"), allow_pickle=False)
            alternative = prepared_alternative(arm, source, target, initial)
            old, control, control_detail, selected = run_case(
                key, candidate_builder=lambda *_: alternative.copy(), start_dir=START,
                freeze_dense=False, commit=commit_together,
            )
            sx, _, _, cutoff = mesh(source)
            _, edges, _, _ = mesh(target)
            result, details = solve(initial, alternative, edges, sx, cutoff)
            measured = stats(result, source, target)
            if details["optimal"]:
                assert measured["cont"] + 1e-12 >= control["cont"]
            for label, mapping in (("control", selected), ("binary", result)):
                np.save(OUTPUT / f"{key}_{label}.npy", mapping, allow_pickle=False)
            rows.append(dict(key=key, prior={k: old[k] for k in METRICS},
                             control={k: control[k] for k in METRICS}, control_detail=control_detail,
                             measured={k: measured[k] for k in METRICS}, details=details))
            print(json.dumps(rows[-1]), flush=True)
    (OUTPUT / "probe.json").write_text(json.dumps(rows, indent=2), encoding="utf8")


def batch(pair):
    source, target = pair
    statuses = []
    for arm in BASES:
        key = stem(arm, source, target)
        path = OUTPUT / "results" / (key + ".json")
        prior = read(START / path.name)
        statuses.append(prior["status"])
        if path.is_file():
            continue
        if prior["status"] != "ok":
            save(path, prior)
            continue
        initial = np.load(START / (key + ".npy"), allow_pickle=False)
        candidate = prepared_alternative(arm, source, target, initial)
        old, control_scores, checks, control = run_case(
            key, candidate_builder=lambda *_: candidate.copy(), start_dir=START,
            freeze_dense=False, commit=commit_together,
        )
        sx, _, _, cutoff = mesh(source)
        _, edges, _, _ = mesh(target)
        selected, details = solve(initial, candidate, edges, sx, cutoff, time_limit=4.0)
        control_rank = (checks.get("net_cont_edges", 0), -int(np.count_nonzero(control != initial)))
        binary_rank = (details["net_cont_edges"], -details["changed"])
        if details["optimal"]:
            assert binary_rank >= control_rank
        fallback = control_rank > binary_rank
        if fallback:
            selected = control
        after = stats(selected, source, target)
        assert old == prior["refined"]
        assert all(after[k] >= old[k] for k in ("cont", "cov"))
        assert after["coincident_edges"] <= old["coincident_edges"]
        save(path, prior | dict(
            coverage=old, refined=after, changed=int(np.count_nonzero(selected != initial)),
            commit={"selection_optimal": details["optimal"], "net_cont_edges": max(control_rank, binary_rank)[0]},
            binary=details, binary_control=control_scores, binary_used_control=fallback,
        ), selected)
    return statuses


if __name__ == "__main__":
    main()
