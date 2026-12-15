from itertools import combinations

import numpy as np
import pytest

from src.allocate import assign
from src.clock_field import (
    HALF,
    certified,
    convex_events,
    moment_bounds,
    moment_events,
    network,
    physical,
    rate,
    reference,
    speed,
    tiers,
    uniform,
)
from src.data import OUT
from src.envelope import choose, extrema, verify


@pytest.mark.parametrize("seed", range(8))
def test_optimistic_selector_is_exact(seed):
    rng = np.random.default_rng(seed)
    n, m = 11, 13
    length = rng.integers(3, m + 1, size=n)
    upper = rng.integers(1, 8, size=(n, m)).astype(float)
    target = upper - rng.integers(0, 4, size=(n, m))

    def run(rule):
        seen = set()

        def pay(rows, cols):
            for i, j in zip(rows, cols, strict=True):
                assert j < length[i] and (i, j) not in seen
                seen.add((i, j))
            return target[rows, cols]

        rec = verify(upper, length, pay, **rule)
        want, order, size = choose(target, length, **rule)
        assert np.array_equal(rec.selected, want)
        assert np.array_equal(rec.size, size)
        assert len(seen) == sum(rec.rounds) == rec.observed.sum()
        assert np.all(~rec.selected | rec.observed)
        valid = np.arange(m)[None, :] < size[:, None]
        assert np.array_equal(order[valid], rec.order[valid])

    for k in [1, 2, 3]:
        run(dict(depth=k))
        run(dict(total=int(k * n), floor=1, ceiling=5))


def test_allocation_brute_force():
    x = np.array([[3.0, 2.0, 0.7], [0.9, 0.85, 0.82]])
    n = 2
    lengths = np.array([3, 3])
    for k in range(2, 7):
        a, b = assign(x, lengths, [k])[0]
        feasible = [comb for comb in combinations(range(6), k) if min(comb) < 3 <= max(comb)]
        best = max(sum(x.ravel()[i] for i in c) for c in feasible)
        assert x[0, :a].sum() + x[1, :b].sum() == pytest.approx(best)
    with pytest.raises(ValueError):
        assign(x[:, ::-1], lengths, [3])
    with pytest.raises(ValueError):
        assign(x, lengths, [n - 1])
    with pytest.raises(ValueError):
        verify(x, lengths, lambda a, b: x[a, b] + 0.05, depth=2)


def test_tree_sweep_covers_holdout():
    from catboost import CatBoostClassifier

    rng = np.random.default_rng(80)
    x = rng.random((100, 3)).astype("f")
    net = CatBoostClassifier(
        iterations=12, depth=4, allow_writing_files=False, verbose=False, thread_count=1
    )
    net.fit(x, ((x[:, 0] + x[:, 2]) > 1).astype(int))
    lo, hi, N = extrema(net, x[:, :2])
    s = net.predict(x, prediction_type="RawFormulaVal")
    assert N > 1 and np.all(s >= lo) and np.all(s <= hi)


def test_signed_coeff_families():
    x = np.linspace(0, 1, 231)
    y = np.linspace(0, HALF, 73)
    g = speed(x[:, None], y)
    z = 1 - np.exp(-y)
    assert np.allclose(physical(z, x[:, None]), g * (1 - z))
    assert np.all(np.diff(1 / g, 2, axis=1) >= -1e-14)
    true = reference(x)
    assert np.max(abs(true - reference(x, 63))) < 1e-13
    assert np.all(true <= uniform(x, 64) + 1e-15)
    assert np.allclose(true[0], HALF)
    assert np.max(abs(true - uniform(x, 128))) < 1e-6
    m = moment_bounds()
    assert np.array_equal(np.load(OUT / "moments.npy"), m)
    assert m.nbytes == 208 and np.all(m[0] <= m[1] + 1e-15)
    v = x / (1 + x)
    assert np.allclose(
        m[0] @ np.vander(v, len(m[0]), increasing=True).T / (1 + x), true, rtol=0, atol=5e-11
    )


@pytest.mark.parametrize("kind", ["monotone", "convex", "moments"])
def test_resolve_and_reject_true_ties(kind):
    x = np.linspace(0, 1, 81)
    exact = reference(x)
    fn = {
        "monotone": certified,
        "convex": convex_events,
        "moments": lambda x, t: moment_events(x, t, moment_bounds(12, 8192)),
    }[kind]
    d, n = fn(x, exact)
    assert np.all(d == 0)
    d, n = fn(x, exact + np.array([[-0.001], [0.001]]))
    assert np.all(d[0] == -1) and np.all(d[1] == 1)
    with pytest.raises(ValueError):
        fn(1.2, 0.0)
    with pytest.raises(ValueError):
        fn(0.1, -1.0)


def test_level_separation_even_when_learned():
    levels = tiers([[4], [2, 4], [0, 2, 4]], 7)
    assert levels.tolist() == [2, 3, 1, 3, 0, 3, 3]
    x = np.linspace(0, 1, 7)
    with np.load(OUT / "speed.npz") as params:
        val = network(x[:, None], np.linspace(0, HALF, 100), params)
        assert val.min() >= 1 and val.max() <= 2
        for mesh in [1, 8, 128]:
            est = uniform(x, mesh, params)
            for k in range(4):
                time = rate(levels) * 8**k
                assert np.array_equal(time >= est, levels <= k)
                y, c = moment_events(x, time, np.load(OUT / "moments.npy"))
                assert np.all(c == 0) and np.array_equal(y > 0, levels <= k)
    with pytest.raises(ValueError):
        tiers([[1], [0, 2]], 3)
    with pytest.raises(ValueError):
        tiers([[1, 1]], 3)
