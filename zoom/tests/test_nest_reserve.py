from itertools import product

import numpy as np
import pytest

from src.nest_reduce import Reduced
from src.nest_reserve import ReservePlan


def fixture(seed):
    g = np.random.default_rng(seed + 860)
    n = 3 + seed % 5
    d = int(g.integers(1, 8))
    p = g.integers(0, 8, (n, d)) / 9
    q = g.integers(np.round(p * 9).astype(int), 9) / 9
    fees = g.integers(1, 11, n)
    caps = np.sort(g.integers(1, fees.sum(), 3))
    w = g.random(d)
    if seed % 10 == 0:
        q = p
    t = Reduced(p, q, fees)
    displays = np.asarray(list(product([False, True], repeat=n)), bool)
    all_scores = t.value(displays, w)
    sizes = displays @ fees
    idx = np.argmax(np.where(sizes[None, :] <= caps[:, None], all_scores, -1), axis=1)
    first = np.logical_and.accumulate(displays[idx][::-1], axis=0)[::-1]
    arrival = np.asarray(list(product(range(4), repeat=n)))
    masks = arrival[:, None, :] <= np.arange(3)[None, :, None]
    masks = masks[np.all(masks @ fees <= caps, 1)]
    values = all_scores[masks @ (1 << np.arange(n - 1, -1, -1))].sum(1)
    return t, w, caps, displays[idx], all_scores[idx], first, float(values.max())


@pytest.mark.parametrize("seed", range(280))
def test_reused_global_reserve_and_all_interrupted_searches(seed):
    t, w, b, raw, upper, first, true = fixture(seed)
    for reserve, inner, turns in ((0, 1, 1), (3, 3, 3), (127, 4097, 2)):
        job = ReservePlan(t, w, b, reserve=reserve, inner=inner, passes=turns, tol=1.0e-10)
        state = job.resume(raw, upper, first)
        for k in (0, 1, 3, 16, 128, 10000):
            v = job.advance(k)
            assert v.upper <= state.upper + 1.0e-8
            assert v.value >= state.value - 1.0e-9
            assert v.value <= true + 1.0e-9
            assert true <= v.upper + 1.0e-8
            assert not (v.views[:-1] & ~v.views[1:]).any()
            assert np.all(v.views @ t.cost <= b)
            assert v.value == pytest.approx(t.value(v.views, w).sum(), abs=1.0e-9)
            state = v
        if inner == 4097:
            assert v.gap <= 1.0e-8
            assert v.value == pytest.approx(true, abs=1.0e-8)


def test_interface_rejects_bad_resume():
    t, w, caps, raw, upper, first, _ = fixture(3)
    for args in (dict(reserve=-1), dict(relative=1.5), dict(probe=False)):
        with pytest.raises(ValueError):
            ReservePlan(t, w, caps, **args)
    for a, b in [(raw[:-1], upper), (raw, upper - 1), (raw, upper[:1]), (raw.astype(float), upper)]:
        with pytest.raises(ValueError):
            ReservePlan(t, w, caps).resume(a, b, first)
    j = ReservePlan(t, w, caps)
    j.resume(raw, upper, first)
    with pytest.raises(RuntimeError):
        j.resume(raw, upper, first)


@pytest.mark.parametrize("seed", range(320))
def test_joint_affine_and_nonlinear_agree(seed):
    from src.nest_mixed import Mixed

    t, w, b, raw, upper, first, true = fixture(seed + 500)
    for count, inner in ((seed % 4, 1), (3 + seed % 22, 1025)):
        job = Mixed(
            t,
            w,
            b,
            reserve=count,
            inner=inner,
            passes=1 + seed % 3,
            tol=1.0e-10,
            cells=(37, 512, 600000)[seed % 3],
            rounds=1 + seed % 4,
            priority=("weight", "mismatch", "cost", "loss", "clash")[seed % 5],
        )
        state = job.resume(raw, upper, first)
        for k in (0, 1, 7, 10000):
            v = job.advance(k)
            assert v.upper <= state.upper + 1.0e-8
            assert v.value >= state.value - 1.0e-9
            assert v.value <= true + 1.0e-9
            assert true <= v.upper + 1.0e-8
            assert not (v.views[:-1] & ~v.views[1:]).any()
            assert np.all(v.views @ t.cost <= b)
            assert v.value == pytest.approx(t.value(v.views, w).sum(), abs=1.0e-9)
            state = v
        if inner > 1000:
            assert v.gap <= 1.0e-8
            assert v.value == pytest.approx(true, abs=1.0e-8)
