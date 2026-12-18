from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import check_grad

from experiments.acacia_fit import outcomes
from src.acacia import inventory
from src.acacia_fit import losses, objective, sample, selection, train
from src.acacia_flow import Q


def test_equal_weight_before_any_fit():
    ptr = np.array([0, 5, 6, 18])
    w = sample(ptr)
    assert_allclose(np.add.reduceat(w, ptr[:-1]), 1.0)
    p = np.zeros((18, 4))
    p[[0, 5, 6]] = Q
    z = losses(p, np.zeros(18), ptr)
    assert_allclose(z[:, 0], [0.2, 1.0, 1 / 12])
    assert selection(np.zeros((480, 12)))[0]["selected"] == 1


def test_finite_difference_logit():
    g = np.random.default_rng(16)
    x = g.normal(size=(30, 7))
    x[:, -1] = 1.0
    y = g.integers(2, size=30)

    def f(b):
        return objective(b, x, y, np.full(30, 1.0 / 30), 0.1)

    assert check_grad(lambda b: f(b)[0], lambda b: f(b)[1], g.normal(size=7)) < 1.0e-6


def test_repeated_mark_across_disjoint_places():
    source = (("abc",), ("ab",), ("c",), (), ("ab", "c"))
    z = SimpleNamespace(
        views=(((0, 1),), ((3, 4),), ((7, 8),), (), ((3, 4), (7, 8))),
        source=source,
        outcome=inventory(source),
    )
    y = outcomes(z, [(0, 1, 1), (3, 4, 2)], "ab")
    assert y.tolist() == [True, True, False, False, True]
    assert not outcomes(z, [], "").any()


def test_quantized_outputs_and_unseen_items():
    try:
        pytest.importorskip("lightgbm")
    except OSError as exc:
        if "libomp" not in str(exc):
            raise
        pytest.skip("Optional LightGBM runtime is missing libomp")
    g = np.random.default_rng(112)
    data = []
    truth = []
    for j in range(3):
        ptr = 30 * np.arange(31)
        x = g.normal(size=(ptr[-1], 20)).astype("f")
        x[:, 0] = np.arange(len(x)) % 225
        p = g.random(size=(len(x), 5))
        y = x[:, 2] > 0
        data.append((j, ptr, x, p))
        truth.append(y)
    q, stats = train(data, truth, [0, 1])
    v = q.predict(*data[2][2:])
    assert v.dtype == np.dtype("i4") and v.shape == (900, 12)
    assert not v[data[2][2][:, 0] == 0].any()
    assert v.max() <= Q and v.min() >= 0 and stats["n"] == 60
    truth[2][:] = ~truth[2]
    alt, r2 = train(data, truth, [0, 1])
    assert stats == r2 and np.array_equal(v, alt.predict(*data[2][2:]))
