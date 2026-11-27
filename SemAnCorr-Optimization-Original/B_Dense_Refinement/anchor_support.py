"""Audit locally inconsistent dense pins without reading the official part labels."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from audit import ARCHIVE, BASES, ROOT, descriptors, graph, maps, mesh, read, stem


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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT / "patch/results")
    args = p.parse_args()
    totals = {a: Counter() for a in BASES}
    cats = defaultdict(lambda: {a: Counter() for a in BASES})
    cases = {}
    for source, target in read(ARCHIVE / "pairs.json"):
        files = {a: args.results / (stem(a, source, target) + ".npy") for a in BASES}
        if not all(path.is_file() for path in files.values()):
            continue
        sx, _, _, s_limit = mesh(source)
        tx, edges, _, t_limit = mesh(target)
        original = np.linalg.norm(tx[edges[:, 0]] - tx[edges[:, 1]], axis=1)
        for arm in BASES:
            m = np.load(files[arm], allow_pickle=False)
            *_, pins = maps(arm, source, target)
            suspects = unsupported_pins(source, target, m, pins)
            is_pin = np.zeros(len(tx), dtype=bool)
            is_pin[pins] = True
            suspect = np.zeros(len(tx), dtype=bool)
            suspect[suspects] = True
            distance = np.linalg.norm(sx[m[edges[:, 0]]] - sx[m[edges[:, 1]]], axis=1)
            fails = distance > s_limit
            pin_pin = is_pin[edges].all(axis=1)
            touched = suspect[edges].any(axis=1)
            row = Counter(pairs=1, pins=len(pins), suspect_pins=len(suspects),
                          fixed_failures=int((pin_pin & fails).sum()),
                          fixed_failures_touching_suspect=int((pin_pin & fails & touched).sum()),
                          short_long_jump_support=int(((original <= t_limit) &
                                                       (distance > 2 * s_limit) & touched).sum()),
                          total_failures_touching_suspect=int((fails & touched).sum()))
            totals[arm].update(row)
            cats[source.rsplit("_", 1)[0]][arm].update(row)
            cases[stem(arm, source, target)] = row
    result = dict(totals=totals, categories=cats, pairs=cases)
    (args.results.parent / "anchor_support_audit.json").write_text(json.dumps(result, indent=2),
                                                                  encoding="utf8")
    print(json.dumps(totals, indent=2), flush=True)


if __name__ == "__main__":
    main()
