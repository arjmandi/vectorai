from dataclasses import replace
from fractions import Fraction as F

import numpy as np
import pytest

from src.cube_exact import one
from src.cube_features import Message, Screen
from src.cube_models import (
    FIRST,
    MODELS,
    PROBES,
    after,
    design,
    learn,
    recover,
    split_blocks,
    targets,
    train_follow,
)
from src.cube_table import Table, intervals, resamples
from src.probes_read import instruments


def cases(n=6):
    question = "When were the guards summoned?"
    docs = ("The guards were here.", "None.", "Here is the guard", "They left that night.")
    position = (2, 5, 6, 15)
    p = np.array([[30 + s.bit_count() * 43 + s + i for s in range(16)] for i in range(n)])
    return p, [Screen(question, docs, position, row) for row in p]


def test_folds_and_resampling():
    b = np.repeat([3, 10, 12], [3, 2, 5])
    assert len(list(split_blocks(b))) == 3
    assert len(list(split_blocks(np.array([1, 1]), True))) == 2
    with pytest.raises(ValueError):
        list(split_blocks(np.array([1, 1])))
    i, w = resamples(b, 100)
    assert w.shape == (101, 3) and np.all(w.sum(1) == 3)
    assert np.all(w[0] == 1) and np.all(np.unique(b)[i] == b)
    y = w @ np.bincount(i)
    assert y[0] == 10 and 6 <= y.min() < y.max() <= 15
    a = intervals(y, family=4)
    assert a["adjusted_lower"] <= a["lower"] <= a["upper"] <= a["adjusted_upper"]


def test_observed_label_round_trip_is_exact_on_identifying_designs():
    data = np.random.default_rng(16).uniform(size=(6, 16))
    _, docs = cases()
    known = {mode: targets(data, mode) for mode in MODELS}
    for mode in MODELS:
        assert len(design(docs[0], mode)) == known[mode].shape[1]
    result = recover(known)
    np.testing.assert_array_equal(result["direct"], data)
    expected = data - data[:, :1]
    for k in ("field", "forward", "reverse", *PROBES[1:]):
        np.testing.assert_allclose(result[k], expected, atol=1e-12)
    d = instruments()["d4"]
    np.testing.assert_allclose(
        result["d4"][:, 1:],
        expected[:, 1:] @ np.asarray(d.matrix, float).T @ np.asarray(d.ls, float).T,
        atol=1e-12,
    )
    assert np.max(abs(result["d4"] - expected)) > 1e-3


def test_access_control_uses_only_the_chosen_reply():
    money, docs = cases()
    data = np.random.default_rng(7).uniform(size=money.shape)
    x, y = train_follow(docs[:3], data[:3], lambda i, s: Message("Yes.", 3, False))
    assert x.shape[0] == y.size == 150
    plan = one(money[3:], data[3:]).choose(int(money[3:, 15].sum()) * FIRST // 100)
    seen = []

    def restricted(i, s):
        if s != plan.index[i]:
            raise RuntimeError("Unpurchased reply")
        seen.append((i, s))
        return Message("Unknown", 2, True)

    result = after(docs[3:], money[3:], data[3:], restricted, x, y)
    assert seen == list(enumerate(plan.index))
    assert np.all(result.index == plan.index)
    assert result.seen.all()
    for i, s in enumerate(plan.index):
        for t in range(16):
            if t & s != s or t == s:
                assert result.gain[i, t] == 0


def test_constant_training_panel_and_no_replacements():
    _, docs = cases()
    v = docs[0].v
    pred, log = learn(v, np.zeros(16), v[:0])
    assert log["constant"] and pred.size == 0


def test_info_table_and_subset():
    p, _ = cases()
    g = np.array([[F((i + t) % 4, 4) for t in range(16)] for i in range(6)])
    y = np.ones_like(p)
    b = np.repeat([1, 2, 3], 2)
    d = Table(100000 * b + np.arange(6), b, p, g, y - 1, g == 0, y, y, y / 2, y / 3)
    assert d.subset([3, 5]).n == 2
    with pytest.raises(ValueError):
        replace(d, unknown=y.astype(bool))
    with pytest.raises(ValueError):
        replace(d, item=d.item[::-1])
