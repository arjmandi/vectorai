from itertools import product

import numpy as np
import pytest

from src.pledge import (
    ALWAYS,
    CONTROL,
    KINDS,
    NAMES,
    PRIMARY,
    VISIBLE,
    Envelope,
    Proposal,
    dispatch,
    hindsight,
    leaf_limits,
    lower,
    opportunity,
)


def test_an_oblivious_tree():
    rng = np.random.default_rng(16)
    for n in range(6):
        w = rng.normal(size=2**n)
        for bits in product([0, 1], repeat=n):
            lo, hi = leaf_limits(w, bits)
            for i in range(len(w)):
                allowed = [
                    x
                    for j, x in enumerate(w)
                    if all((i ^ j) & (1 << k) == 0 for k, u in enumerate(bits) if u)
                ]
                assert lo[i] == min(allowed) and hi[i] == max(allowed)


def test_bound_on_unknown_splits():
    tree = dict(
        features_info={
            "float_features": [
                dict(feature_index=0, flat_feature_index=28),
                dict(feature_index=1, flat_feature_index=29),
            ]
        },
        scale_and_bias=[1, [0.25]],
        oblivious_trees=[
            dict(
                leaf_values=[0.1, 0.7, -0.5, 0.15],
                splits=[dict(split_type="FloatFeature", float_feature_index=k) for k in [0, 1]],
            ),
            dict(leaf_values=[-0.8], splits=None),
        ],
    )
    obj = Envelope.load(tree)
    lo, hi = obj.range(np.array([[0, 0], [1, 0], [2, 0], [3, 0]]))
    assert np.array_equal(lo[::2], lo[1::2])
    assert np.array_equal(hi[::2], hi[1::2])
    assert (hi > lo).all()
    np.testing.assert_allclose(np.log(lo / (1 - lo)), [-0.45, -0.45, -1.05, -1.05])
    with pytest.raises(ValueError):
        obj.range(np.array([[0, 1]]))
    tree["scale_and_bias"] = [-1, [0.5]]
    with pytest.raises(ValueError):
        Envelope.load(tree)


def test_hybrid_range():
    vals = np.arange(11) / 10
    for a, b in product(vals, repeat=2):
        actual = np.array([lower(g, h) for g, h in product(vals, repeat=2) if g >= a and h <= b])
        assert actual.min() == lower(a, b)


@pytest.mark.parametrize("price", [0.0, 0.05, 0.95, 1.0, 2.4, 8.0, 12.0])
def test_oracle(price):
    stop = np.array([False, True, True, False, True])
    depth = np.array([2, 4, 1, 7, 3])
    oracle = hindsight(stop, depth, price)
    scores = []
    for ask in product([False, True], repeat=len(stop)):
        scores.append((np.where(stop & ask, 0, depth) + np.array(ask) * price).sum())
    assert oracle.sum() == pytest.approx(min(scores))


def test_ties_and_batch_counts():
    s = np.array([0.0, 0.05, 1.0, 0.04, 0.051, 0.6])
    values = dict(zip(KINDS, [s, s[::-1] + (s[::-1] == 0) * 1e-8, np.zeros_like(s)], strict=True))
    eligible = np.array([True, True, True, True, True, False])
    cert = np.array([True, False, False, False, False, False])
    plans = dispatch(eligible, values, cert)
    assert tuple(plans) == NAMES
    assert np.flatnonzero(plans[PRIMARY]).tolist() == [2, 4]
    assert np.array_equal(plans[CONTROL], eligible)
    assert not plans[ALWAYS].any()
    assert np.flatnonzero(plans["direct_batched"]).tolist() == [0, 1]
    assert plans["probability_batched"].sum() == 2
    assert plans["bound"].sum() == 4


def test_selective_observation():
    from types import SimpleNamespace

    from src.dividend import One

    n = 6
    pos = np.arange(n)
    quote = np.tile([0, 1, 0, 0, 0, 0], (n, 1))
    w = np.zeros((n, 90))
    p = Proposal(pos, np.arange(n) / 10, np.ones(n) / 2, w, None, 0.3)
    calls = []

    def issue(i, j):
        calls.extend(i.tolist())
        return quote[i]

    def features(i, j, new):
        return w[i]

    def predict(x, mode):
        return np.full(len(x), 0.1)

    reader = SimpleNamespace(
        context=SimpleNamespace(inputs=features),
        forecasts={"equilibrium": SimpleNamespace(predict=predict)},
    )
    ep = One(np.ones((n, 8)), issue)
    risk = p.observe(reader, ep, np.array([True, False, True, True, False, False]))
    assert calls == [0, 2, 3]
    assert np.flatnonzero(risk <= p.threshold).tolist() == [0, 2]
    with pytest.raises(ValueError):
        p.observe(reader, ep, np.ones(n, dtype=bool))
    assert set(VISIBLE).isdisjoint({0, 1, 2, 3, 4, 5, 12, *range(14, 29)})
    assert np.array_equal(opportunity(np.array([0.0, 1.0, 2.0, 3.0]), 2.0), [1.0, 0.5, 0.0, 0.0])


def test_fully_visible_fitted_trees(tmp_path):
    from catboost import CatBoost

    from src.nearby_model import prob
    from src.pledge_model import tree_limits

    x = np.random.default_rng(295).normal(size=(127, 90)).astype("f")
    y = (x[:, 2] + 2 * x[:, 58] > 0).astype(float)
    reg = CatBoost(
        dict(
            iterations=12,
            depth=4,
            allow_writing_files=False,
            verbose=False,
            thread_count=1,
            loss_function="CrossEntropy",
        )
    ).fit(x, y)
    obj = tree_limits(reg)
    lo, hi = obj.range(reg.calc_leaf_indexes(x, thread_count=1))
    for k in [-25, 0, 25]:
        copy = x.copy()
        copy[:, np.setdiff1d(np.arange(90), VISIBLE)] = k
        q = prob(reg, copy)
        assert np.all(q >= lo - 1e-12) and np.all(q <= hi + 1e-12)
