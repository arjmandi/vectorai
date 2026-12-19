import numpy as np
import pytest

from src.holly import Sheet, legal
from src.holly_books import LEVELS, MODES, Case, geometry
from src.holly_upper import sharp
from src.mimosa_spans import joint
from src.native import extension


def test_every_boundary_query_matches_the_python_marginal_construction():
    module = extension("holly_books")
    rng = np.random.default_rng(42)
    for n in (1, 2, 3, 5, 7, 10, 19, 32):
        i, j = np.indices((n, n))
        for w in set((1, 2, n + 1, n // 2 + 1, n)):
            p = rng.integers(0, 200000, size=(n, n)) * ((i <= j) & (j - i < w))
            for d in (1, 2, 4, 5, n + 1):
                grid = Sheet.write(p, d, w)
                want = [
                    (*grid.bounds(a, b), *sharp(grid, w, a, b))
                    for a in range(n)
                    for b in range(a + 1, n + 1)
                ]
                allocated, useful, got = module.inspect_grid(p, w, d)
                assert np.array_equal(want, got)
                assert (
                    useful
                    <= allocated
                    == 2 * (n + 1) + 2 * ((n - 1) // d) * max(0, min(n - 1, w - 2))
                )
    for p in legal(4, 3, 2):
        for d in (1, 2, 3, 4):
            h = Sheet.write(p, d, 3)
            got = module.inspect_grid(p, 3, d)[-1]
            assert [tuple(x[2:]) for x in got] == [
                sharp(h, 3, a, b) for a in range(4) for b in range(a + 1, 5)
            ]


def test_reordered_documents_contiguous_boundary_and_omissions():
    v = ((), ((1, 4), (7, 8)), ((1, 8),))
    r, m = geometry(v, [3, 0], np.array([0, 2, 5]))
    assert r == ((0, 0, 1), (0, 0, 2), (1, 1, 3)) and m == [[], [0, 2], [1, 2]]
    with pytest.raises(ValueError):
        geometry(v, [0, 1], np.array([0, 2, 5]))
    with pytest.raises(ValueError):
        geometry((((0, 1), (1, 2)),), [0], np.array([0, 2]))


def test_exact_values_and_union_sweep_match_independent_logit_queries():
    rng = np.random.default_rng(733)
    # First physical document is second in the reader order.
    anchors = [105, 1]
    ptr = np.array([0, 191, 295])
    paths = [
        ((), ((1, 20),), ((1, 220),)),
        (((97, 122),), ((97, 180),), ((97, 200),)),
        (((8, 21), (99, 108)), ((2, 21), (98, 108)), ((1, 105), (110, 130))),
        (((40, 45),), ((40, 115),), ((40, 230),)),
    ]
    c = Case.make(paths, anchors, ptr)
    for i, mode in enumerate(MODES):
        x = rng.normal(size=(295, 4))
        b = rng.normal(size=2)
        d = rng.normal(size=224)
        ref, prob = joint(x, ptr, b, d, 2, mode)[:2]
        logz = ref[0, 1]
        top, conditions, views, credit = c.solve(mode, x, ptr, b, d, logz, prob, i)
        assert views.shape == (len(LEVELS), 3)
        seen = set()
        actual = []
        for j, a, t in c.runs:
            part = x[ptr[j] + a : ptr[j] + t]
            s, p = joint(part, [0, t - a], b[j : j + 1], d, 1, mode)[:2]
            actual.append(np.exp(s[0, 1] - logz) * p[0])
            seen.update((j, lft, r) for lft in range(a, t) for r in range(lft + 1, t + 1))
        assert top["sweep_atoms"] == len(seen) < top["separate_atoms"]
        assert top["possible"] == ref[0, 0]
        for j, v in enumerate(c.groups):
            q = sum(actual[k] for k in v)
            assert (
                -1e-12 <= q - credit[j] / (1 << 23) < len(seen) / (1 << 45) + 1 / (1 << 23) + 1e-12
            )
        assert all(t["wrong"] == 0 for t in conditions)
        assert all(
            t["total_atoms"] == ref[0, 0] + t["added_atoms"] for t in conditions if t["step"]
        )


def test_disjoint_menu_and_empty_display():
    x = np.zeros((4, 4))
    b = np.zeros(1)
    d = np.zeros(224)
    ptr = np.array([0, 4])
    ref, p = joint(x, ptr, b, d, 1, "endpoints")[:2]
    c = Case.make([((), ((101, 102),), ((99, 103),))], [1], ptr)
    a, rows, v, t = c.solve("endpoints", x, ptr, b, d, ref[0, 1], p, 1)
    assert a["sweep_atoms"] == 0 and a["margin"] == 0
    assert (t == 0).all() and (v == 0).all() and all(z["initial"] for z in rows)
    with pytest.raises(ValueError):
        c.solve("endpoints", x, ptr, b, d, ref[0, 1], p * 0, 1)


def test_invalid_geometries_and_wrong_mass_are_rejected():
    code = extension("holly_books")
    with pytest.raises(ValueError):
        code.inspect_grid(np.ones((4, 4), "i8"), 4, 2)
    with pytest.raises(ValueError):
        code.inspect_grid(np.eye(4, dtype="i8"), 4, 0)
    with pytest.raises(ValueError):
        code.inspect_grid(np.diag([-2, 1]), 1, 2)
