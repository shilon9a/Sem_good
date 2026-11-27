"""Commit mutually compatible connected moves with a single coverage constraint."""

import json

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, eye, hstack, vstack
from scipy.sparse.csgraph import connected_components

from arap_spread import ASSIGNMENT, OUTPUT
from audit import read
from joint_fusion import METRICS, run_case, select_components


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


def main():
    records = []
    for row in read(OUTPUT / "probe.json"):
        key = row["key"]
        alternative = np.load(OUTPUT / (key + "_rigid_restart.npy"), allow_pickle=False)
        old, new, details, result = run_case(
            key, candidate_builder=lambda *_: alternative, start_dir=ASSIGNMENT / "results",
            freeze_dense=False, commit=commit_together,
        )
        np.save(OUTPUT / (key + "_connected_joint.npy"), result, allow_pickle=False)
        records.append(dict(key=key, start={k: old[k] for k in METRICS}, measured={k: new[k] for k in METRICS},
                            details=details))
    report = json.dumps(records, indent=2)
    (OUTPUT / "connected_joint_probe.json").write_text(report, encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
