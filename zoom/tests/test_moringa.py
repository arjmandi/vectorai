from itertools import product

import numpy as np
import pytest

from src.moringa import METHODS, SCALE, Solver, audit_mass, distribution, masses


def to_intervals(n, mask, cuts):
    runs = []
    for j in range(n):
        if mask & (1 << j):
            if runs and runs[-1][1] == cuts[j]:
                runs[-1] = (runs[-1][0], cuts[j + 1])
            else:
                runs.append((cuts[j], cuts[j + 1]))
    return runs


def length(mask, cuts):
    return sum(cuts[i + 1] - cuts[i] for i in range(len(cuts) - 1) if mask & (1 << i))


def cover(screen, n, cuts, cap, budget, pin):
    out = 0
    prev = -1
    assert (screen[:, 0] >= 0).sum() <= cap
    for a, z in screen:
        if a < 0:
            assert z == -1
            continue
        assert prev < a < z and a in cuts and z in cuts
        for i in range(n):
            if a <= cuts[i] and z >= cuts[i + 1]:
                out |= 1 << i
        prev = z
    assert length(out, cuts) <= budget and out & pin == pin
    return out


@pytest.mark.parametrize("seed", range(6))
def test_exhaustive(seed):
    rng = np.random.default_rng(seed + 941)
    for it in range(6):
        n = 5 + it % 2
        cap = 1 + it % 3
        cuts = np.cumsum([0, *rng.integers(1, 4, n)]).tolist()
        required = 1 << rng.integers(n) if it % 3 else 0
        widths = (3, 5, 8)
        valid = [
            x
            for x in range(1 << n)
            if (x & required) == required and len(to_intervals(n, x, cuts)) <= cap
        ]
        masks = rng.integers(1, 1 << n, size=9)
        units = [to_intervals(n, x, cuts) for x in masks]
        weight = rng.integers(0, 30, size=len(masks))
        if it == 0:
            weight[:] = 1
        exact = {x: weight[(masks & x) == masks].sum() for x in valid}
        ok = [[x for x in valid if length(x, cuts) <= w] for w in widths]
        oracle = max(
            exact[a] + exact[b] + exact[c]
            for a, b, c in product(*ok)
            if (a & b) == a and (b & c) == b
        )
        prices = [min(length(x, cuts) for x in valid if (x & m) == m) for m in masks]
        planner = Solver(cuts, units, to_intervals(n, required, cuts), 0, widths, cap)
        for k in METHODS:
            steps = 1 if k in ("ends", "outer") else 9
            y = planner.solve(weight, k, steps)
            assert np.array_equal(prices, y.cost)
            assert np.all(y.score <= oracle) and np.all(y.history[:, 3] >= oracle)
            assert np.array_equal(audit_mass(y.path, units, weight), y.history[:, :3])
            assert y.score[0] == audit_mass(y.baseline, units, weight).sum(1).max()
            for group in (y.path, y.baseline, y.free):
                for layout in group:
                    a, b, c = [
                        cover(z, n, cuts, cap, w, required)
                        for z, w in zip(layout, widths, strict=True)
                    ]
                    if group is not y.free:
                        assert (a & b) == a and (b & c) == b
            if k not in ("ends", "outer"):
                init = planner.solve(weight, k, 1)
                assert np.array_equal(init.path[0], y.path[0])
                assert y.gap[-1] <= init.gap[0]


def test_impossible_and_zero():
    planner = Solver([0, 5, 20, 25], [], [], 0, [1, 5, 25], 3)
    y = planner.solve(np.zeros(0, "i"), "cross", 2)
    assert (y.gap == 0).all() and (y.path[:, 0] == -1).all()
    z = Solver([0, 1, 2, 60, 61], [[(0, 1), (60, 61)], [(1, 60)]], [(0, 1)], 0, [1, 2, 3], 2)
    result = z.solve(np.array([20, 80]), "cross", 17)
    assert result.cost.tolist() == [2, 60]
    assert (result.score == 40).all() and (result.gap == 0).all()


def test_quantized():
    for logits in (np.array([]), np.zeros(13), np.array([1000.0, -2000.0]), np.arange(352)):
        p, absent = distribution(logits)
        q = masses(p)
        assert 0.0 <= absent <= 1
        if not len(q):
            assert absent == 1.0
            continue
        assert q.sum() == SCALE and np.max(np.abs(p - q / SCALE)) <= 1.0 / SCALE
        assert np.allclose(p, np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum())
    a = masses(np.full(3, 1 / 3))
    assert a[0] == a[1] + 1 == a[2] + 1


@pytest.mark.parametrize("names", [("moringa", "oregano_place"), ("oregano_place", "moringa")])
def test_moringa_and_oregano_place_in_one_interpreter(names):
    import subprocess
    import sys
    from pathlib import Path

    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "from src.native import extension\n"
            "for k in sys.argv[1:]: extension(k)\n"
            "x, y = extension('moringa').Planner, extension('oregano_place').Planner\n"
            "assert x is not y\n"
            "assert hasattr(x, 'solve') and hasattr(y, 'solve')\n",
            *names,
        ],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )
