"""Exact reduction of the binary move's template coverage constraints."""

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix


def coverage_constraints(initial, alternatives_for_active, active_ids, template_size, product_variables):
    """Return sparse upper bounds on (vertex choices, edge products, coverage indicators).

    Each active vertex has one binary choice between its initial and alternative
    template vertices. Active indices are distinct, and their order sets the
    order of the vertex choice columns.
    """
    old = np.asarray(initial)[active_ids]
    new = np.asarray(alternatives_for_active)
    n = len(old)
    moved = old != new
    occupancy = np.bincount(initial, minlength=template_size)
    leaving = np.bincount(old[moved], minlength=template_size)
    entering = np.bincount(new[moved], minlength=template_size)
    possible = leaving + entering
    at_risk = (possible > 0) & (occupancy == leaving)
    direct = at_risk & (possible == 1)
    general = np.flatnonzero(at_risk & (possible > 1))
    m = len(general)
    columns = n + product_variables + m

    # With only one potential occupant, occupancy is its own indicator.
    # Its initial contribution cancels from both sides of the coverage floor.
    floor_coeff = direct[old].astype(np.int8) - direct[new]
    floor_vertices = np.flatnonzero(floor_coeff)
    if not m and not len(floor_vertices):
        return csr_matrix((0, columns)), np.empty(0), 0

    row_for_slot = np.full(template_size, -1, dtype=np.intp)
    row_for_slot[general] = np.arange(m)
    old_row, new_row = row_for_slot[old], row_for_slot[new]
    outgoing = np.flatnonzero(moved & (old_row >= 0))
    incoming = np.flatnonzero(moved & (new_row >= 0))
    indicator = n + product_variables + np.arange(m)

    # General slots contribute z_j <= occ_j(x). An occupied slot can set
    # z_j to 1 because occ_j(x) is integer for binary vertex choices.
    rows = np.r_[old_row[outgoing], new_row[incoming], np.arange(m),
                 np.full(len(floor_vertices) + m, m)]
    cols = np.r_[outgoing, incoming, indicator, floor_vertices, indicator]
    values = np.r_[np.ones(len(outgoing)), -np.ones(len(incoming)), np.ones(m),
                   floor_coeff[floor_vertices], -np.ones(m)]
    lhs = coo_matrix((values, (rows, cols)), shape=(m + 1, columns)).tocsr()
    rhs = np.r_[occupancy[general], -np.count_nonzero(occupancy[general])]
    return lhs, rhs, m
