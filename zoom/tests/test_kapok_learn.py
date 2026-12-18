from types import SimpleNamespace

import numpy as np
import pytest

from src.kapok_inputs import Batch
from src.kapok_learn import FAMILIES, base, fit, predict, stages, training
from src.kapok_targets import match


def synthetic(n=100):
    rng = np.random.default_rng(42)
    ptr = np.arange(n + 1) * 20
    keys = ("loc_context", "cross_margin", "witnesses", "closed", "test")
    support = rng.integers(1, 16, ptr[-1], dtype="u2")
    left = rng.integers(0, 100, ptr[-1])
    cost = rng.integers(1, 50, ptr[-1])
    test = rng.normal(size=len(cost))
    q = rng.random(len(cost))
    v = np.column_stack([q, rng.normal(size=len(cost)), np.bitwise_count(support), cost, test])
    y = np.zeros(len(q), "i1")
    for a, z in zip(ptr[:-1], ptr[1:], strict=True):
        if rng.random() < 0.8:
            y[a + test[a:z].argmax()] = 1
    return Batch(
        keys, ptr, v.astype("f"), support, np.column_stack([left, left + cost])
    ).validate(), y


def test_matches():
    bank = SimpleNamespace(
        counts=np.array([1, 1, 2]),
        orig=np.array([[[1, 5], [-1, -1]], [[2, 4], [-1, -1]], [[1, 5], [6, 9]]]),
    )
    assert match(bank, SimpleNamespace(text=(((1, 5),),))).tolist() == [True, False, False]
    assert match(bank, SimpleNamespace(text=(((1, 5), (6, 9)),))).tolist() == [False, False, True]
    assert not match(bank, SimpleNamespace(text=(((1, 5), (6, 9), (10, 11)),))).any()


@pytest.mark.parametrize("initial", ["flat", "evidence"])
def test_all_objectives(initial):
    pytest.importorskip("lightgbm")
    batch, y = synthetic()
    data = training(batch, y)
    calc = batch.response()
    for f in FAMILIES:
        m, rows = fit(batch, y, calc, data, (f, initial), trees=5)
        score = stages(batch, m, initial, rounds=(2, 4, 5))
        for j, k in enumerate((2, 4, 5)):
            np.testing.assert_allclose(score[:, j], predict(batch, m, initial, k), atol=1e-12)
        assert np.isfinite(score).all()
        if f != "rank":
            e = calc.evaluate(f, base(batch, initial), y)
            np.testing.assert_allclose(sum(rows[0]), e.loss)
            assert sum(rows[-1]) < sum(rows[0])
