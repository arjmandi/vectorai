from types import SimpleNamespace

import numpy as np
import pytest

from experiments.guten_timing import NAMES, compare_results, confirm, cycles, run
from src.guten import Shelf
from src.guten_delivery import deliver, verify
from src.guten_display import MEASURES, label
from src.guten_windows import ROWS


def test_text_payload():
    s = Shelf.build(["αβ γδ  ζωή  " * 25, "one two three! " * 100])
    x = np.array([[69, 33, 11], [280, 232, 146]])
    views = deliver(s, x)
    assert len(views[0][0]) == 2 and views[0][0][0][-1].decode().endswith("ζωή")
    r = verify(s, x, views)
    assert r["words"] == 2 * 384 and r["addresses"] == 24 and r["pieces"] > 6
    with pytest.raises(ValueError):
        verify(s, x + 1, views)


def test_presentation_balance():
    a = list(cycles(np.random.default_rng(133)))
    assert all(set(j) == set(NAMES) for j in a)
    assert all(set(j) == set(NAMES) for j in zip(*a, strict=True))


def test_measure_unseen_examples():
    shelf = Shelf.build(["word " * 229, "bit " * 55])
    pairs = [
        (np.array([[2, 6], [212, 257]]), np.array([17, 14])),
        (np.array([[109, 128]]), np.array([80])),
    ]
    modes = ("sparse", "dense", "grid4", "grid16", "common")
    r = {k: run(k, shelf, pairs, None) for k in modes}
    assert compare_results(r["sparse"], r["dense"]) == 0
    case = ("mix", "wide")
    methods = tuple(label(k, *case) for k in MEASURES) + modes[2:4]
    x, g = [np.zeros((2, len(methods), 3), int) for _ in range(2)]
    for i, rec in enumerate(r["sparse"]):
        x[i, : len(ROWS)], g[i, : len(ROWS)] = rec.start, rec.gain
        x[i, len(ROWS)], g[i, len(ROWS)], _ = r["common"][i]
        for j, k in enumerate(modes[2:4], len(ROWS) + 1):
            x[i, j], g[i, j] = r[k][i].start[0], r[k][i].gain[0]
    plan = SimpleNamespace(starts=x, gain=g, methods=methods)
    for k in modes:
        count, _ = confirm(k, r[k], shelf, plan, case)
        assert count > 0 or k == "common"
    payload = run("delivery", shelf, pairs, x[:, 0])
    _, p = confirm("delivery", payload, shelf, plan, case)
    assert p["words"] == 2 * 384
    x[0, 2, 1] += 3
    with pytest.raises(ValueError):
        confirm("sparse", r["sparse"], shelf, plan, case)
