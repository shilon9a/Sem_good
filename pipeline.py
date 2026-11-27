"""Single-pair optimization after SemAnCorr's regional anchoring step."""
import numpy as np

from . import refinement as r
from .geometry import descriptors, mesh
from .spectral import propagate


def match(template, observation, anchors, reverse_anchors=None):
    """Return a template vertex ID for every observation vertex.

    Pass prepared Shape objects and the four anchor index arrays described in
    propagate(). Reverse anchors, when available, use the opposite direction.
    """
    src, tgt = template, observation
    native, smooth, raw = propagate(src, tgt, anchors, guidance=True)
    reverse = None
    if reverse_anchors is not None:
        reverse = propagate(tgt, src, reverse_anchors, guidance=False)[0]
    fixed = np.asarray(anchors[2], dtype=np.int64)
    current = r.spread(native, fixed, src, tgt)[0]

    def relocate(mapping, pins, backward=None, candidates=None):
        return r.refine(src, tgt, native, smooth, mapping, pins, constrained=True,
                        relocate=True, reverse=backward, spectral=candidates)

    current = relocate(current, fixed)
    current = r.patch(src, tgt, current, fixed)[0]
    if reverse is not None:
        current = relocate(current, fixed, reverse)
    supported = np.setdiff1d(fixed, r.unsupported_pins(src, tgt, current, fixed))
    current = relocate(current, supported, reverse)

    xyz, _, _, cutoff = mesh(src)
    observed, edges, _, target_cutoff = mesh(tgt)
    regions = descriptors(src)[0]
    choices = r.proposals(xyz, observed, edges, descriptors(tgt)[0], regions,
                          current, cutoff, target_cutoff)
    current = relocate(current, supported, reverse, choices)
    candidate = r.geometry_proposal(src, tgt, xyz, observed, current, regions, supported, cutoff)
    current, _ = r.fuse(src, tgt, current, candidate, supported, r.select_components)
    current, _ = r.improve(src, tgt, current, None, accelerated=True)

    positions, _ = r.warped_surface(src, tgt, raw)
    no_pins = np.empty(0, dtype=np.int64)
    _, candidate = r.regional_restart(src, tgt, current, raw, positions)
    current, _ = r.fuse(src, tgt, current, candidate, no_pins, r.commit_together)
    _, candidate = r.regional_restart(src, tgt, current, raw, positions)
    candidate = r.local_alternative(src, tgt, current, candidate)
    control, checks = r.fuse(src, tgt, current, candidate.copy(), no_pins, r.commit_together)
    selected, details = r.solve(current, candidate, edges, xyz, cutoff, time_limit=4.0)
    if (checks.get("net_cont_edges", 0), -np.count_nonzero(control != current)) > (
            details["net_cont_edges"], -details["changed"]):
        return control
    return selected
