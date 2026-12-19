"""Replay boundaries, missing information and the two independent budgets."""

import numpy as np
import pytest

from src.word_review import BLOCK, POLICIES, SCREENS, Screen, Signal, display


def planner(n=35, cap=100, seed=3):
    rng = np.random.default_rng(seed)
    q, r = 16, 7
    a, b = rng.uniform(size=(2, n, r, 6))
    signal = Signal(a / a.sum(2, keepdims=True), b / b.sum(2, keepdims=True))
    return Screen(
        rng.normal(size=(n, q)),
        rng.integers(10, 95, (n, q)),
        rng.integers(2, 120, (n, r)),
        signal,
        cap,
    )


@pytest.mark.parametrize("plan", POLICIES)
@pytest.mark.parametrize("level", [1, 2, 4, 8, 16])
def test_local_costs(plan, level):
    x = planner()
    values = x.gain(plan)
    assert values.shape == x.fee.shape and np.isfinite(values).all() and (values >= 0).all()
    fixed = x.fixed(3, plan)
    assert (fixed.sum(1) == 3).all()
    paid = x.purchase(values, level)
    assert x.fee[paid].sum() <= x.limits(level)
    for i in [0, BLOCK]:
        s = slice(i, i + BLOCK)
        assert x.fee[s][paid[s]].sum() <= x.fee[s].sum() * level // 16
    if level > 1:
        half = x.purchase(values, level // 2)
        spend = x.purchase(values, level, half)
        assert not (half & spend).any()
        assert x.fee[half | spend].sum() <= x.limits(level)


@pytest.mark.parametrize("name", SCREENS)
@pytest.mark.parametrize("cap", [1, 50, 100, 1024])
def test_view(name, cap):
    x = planner(cap=cap)
    keep = display(x.prior, x.words, name, cap)
    assert keep.shape == x.prior.shape and keep.dtype == bool
    assert np.all((x.words * keep).sum(1) <= cap)
    if cap == 1:
        assert not keep.any()
    if name not in ("mass", "complete"):
        extra = cap - (x.words * keep).sum(1)
        assert np.all(keep | (x.words > extra[:, None]))


def test_separate_blocks():
    x = planner(33)
    x.fee[:32] = 5
    x.fee[32] = 11
    v = np.zeros_like(x.fee, dtype=float)
    v[-1] = 100
    keep = x.purchase(v, 4)
    assert keep.sum() == 1 and keep[-1, 0]
    assert x.limits(4) == 32 * 7 * 5 // 4 + 11 * 7 // 4
    x.fee[:32] = 1
    assert np.array_equal(keep, x.purchase(v, 4))


@pytest.mark.parametrize("rule", ["change", "count", "whole", "fractional", "slots", "pair"])
def test_worthless_signal(rule):
    x = planner()
    x.signal.positive = x.signal.null.copy()
    assert np.allclose(x.gain(rule), 0, atol=1.0e-14)
    x.signal = None
    with pytest.raises(ValueError):
        x.gain(rule)


def test_empty_and_invalid():
    x = planner()
    assert not x.fixed(0, "early").any()
    assert x.fixed(7, "early").all()
    assert not x.purchase(np.zeros_like(x.fee), 16).any()
    for k in (0, -1, 17, 1.1, True):
        with pytest.raises(ValueError):
            x.purchase(x.fee, k)
    for k in (-1, 8):
        with pytest.raises(ValueError):
            x.fixed(k, "early")
    with pytest.raises(ValueError):
        x.gain("oracle")
    with pytest.raises(ValueError):
        display(x.prior, x.words, "oracle")
    with pytest.raises(ValueError):
        Screen(x.prior, x.words, 0 * x.fee)
    with pytest.raises(ValueError):
        Screen(x.prior, x.words, x.fee[:, :1], x.signal)
