from itertools import product

import numpy as np
import pytest

from src.claim_sheet import Topics
from src.nest_floor import envelope
from src.nest_reduce import Reduced


@pytest.mark.parametrize("seed", range(192))
def test_conditioned_chain_and_all_affine_optima(seed):
    g = np.random.default_rng(seed + 4818)
    d = int(g.integers(1, 8))
    n = 3 + seed % 9
    p = g.random((n, d)) ** 4
    if seed % 3 == 0:
        p[::2] = 0
    q = p + (1 - p) * g.random(p.shape)
    q[2::4] = p[2::4]
    cost = g.integers(1, 12, n)
    t = Reduced(p, q, cost)
    direct = Topics(p, q, cost)
    lock = g.integers(-1, 2, n)
    lock[: seed % 4] = -1
    w = g.random(d)
    if seed % 7 == 0:
        lock[:] = int([-1, 1][seed % 2])
    if seed % 17 == 0:
        lock[:] = 0
    short = t.shorten(lock)
    idx = short.ids
    x = np.array(list(product([False, True], repeat=len(idx))), bool)
    view = short.expand(x)
    truth = direct.gains(view)
    expected = short.low[None, :] + (short.board.gains(x) if short.board else 0.0)
    np.testing.assert_allclose(truth, expected, rtol=2.0e-11, atol=2.0e-11)
    b = short.spent + g.integers(0, int(cost.sum() + 1), 4)
    for weight in [w, np.eye(d)]:
        price = float(g.random())
        u, a = t.linear(weight, b, lock, price)
        v, _ = direct.linear(weight, b, lock, price)
        np.testing.assert_allclose(u, v, atol=1.0e-10)
        value = np.sum(direct.gains(a) * np.asarray(weight)[..., None, :], axis=-1) - price * (
            a @ cost
        )
        np.testing.assert_allclose(value, u, atol=1.0e-10)
        assert not np.any(a[..., lock < 0])
        assert np.all(a[..., lock > 0])
    cuts, m = t.sensitivity(w, int(b[0]), lock)
    target, _ = direct.sensitivity(w, int(b[0]), lock)
    np.testing.assert_allclose(cuts, target, atol=1.0e-10)
    assert direct.gains(m) @ w == pytest.approx(cuts.max(), abs=1.0e-10)


@pytest.mark.parametrize("seed", range(240))
def test_conditional_ceiling_even_under_early_truncation(seed):
    g = np.random.default_rng(seed + 37371)
    n = 3 + seed % 8
    d = int(g.integers(1, 6))
    p = g.integers(0, 7, (n, d)) / 8
    q = g.integers((p * 8).astype(int), 8) / 8
    cost = g.integers(1, 5, n)
    w = g.random(d)
    t = Reduced(p, q, cost)
    direct = Topics(p, q, cost)
    z = g.choice([-1, 0, 1], p=[0.12, 0.76, 0.12], size=n)
    cap = int((z == 1) @ cost + g.integers(0, cost.sum() * 0.7 + 1))
    v = np.asarray(list(product([False, True], repeat=n)), bool)
    v = v[(v @ cost <= cap) & np.all((z == 0) | ((z == 1) == v), 1)]
    score = direct.value(v, w)
    threshold = score.max() * g.uniform(0.66, 1.05)
    ceil = np.inf if seed % 3 == 0 else score.max() + 1.0e-10
    f = envelope(
        t, w, cap, z, threshold, steps=(1, 3, 111, 500)[seed % 4], ceil=ceil, revise=seed % 2 == 0
    )
    np.testing.assert_allclose(direct.value(f.plans, w), f.scores, atol=1.0e-10)
    assert (f.plans @ cost <= cap).all()
    assert (f.forced >= threshold - 1.0e-10).all()
    for i in range(n):
        for bit in (0, 1):
            bound = f.forced[bit, i]
            target = np.max(score[v[:, i] == bit], initial=threshold)
            assert target <= bound + 1.0e-9
