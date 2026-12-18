from itertools import product

import numpy as np
from scipy.special import softmax

from src.lavender_fit import (
    FORMS,
    Supervision,
    affine,
    features,
    folds,
    keep,
    objective,
    optimum,
    reward,
)


def test_product_value_and_derivative_against_joint_enumeration():
    rng = np.random.default_rng(433)
    x = rng.normal(size=(6, 3))
    y = np.array([2, 0, 1, 1, 0, 0])
    g = np.array([0, 1, 0, 1, 0, 2])
    s, grad = reward(x, y, g)
    q = softmax(x / 0.6, axis=1)
    got = 0
    for group in range(3):
        ii = np.flatnonzero(g == group)
        for act in product(range(3), repeat=len(ii)):
            if np.array_equal(act, y[ii]):
                got += np.prod(q[ii, act]) / 3
    np.testing.assert_allclose(s, got)
    v = rng.normal(size=x.shape)
    d = 1e-5
    np.testing.assert_allclose(
        (reward(x + d * v, y, g)[0] - reward(x - d * v, y, g)[0]) / (2 * d),
        np.sum(v * grad),
        atol=1e-9,
    )
    y[3] = -1
    _, u = reward(x, y, g)
    assert (u[g == 1] == 0).all()


def test_linear_log_plus_utility_and_intercept():
    rng = np.random.default_rng(123)
    x = affine(rng.normal(size=(45, 6)), 0.0, 1.0)
    y = rng.integers(0, 3, len(x))
    y[2] = -1
    group = np.arange(45) % 12
    t = Supervision(y, group, group[::-1])
    start = rng.normal(size=x.shape[1] * 3)
    eps = 1e-5
    for m in ("joint", "each", "shuffle"):
        args = (x, y, t.groups(m), 2.0, 0.1)
        value, grad = objective(start, *args)
        v = rng.normal(size=start.shape)
        num = (objective(start + eps * v, *args)[0] - objective(start - eps * v, *args)[0]) / (
            2 * eps
        )
        np.testing.assert_allclose(grad @ v, num, atol=1e-8)
        out = optimum(x, t, start, m, 2.0, 0.1)
        assert out.success and out.fun < value


def test_prefix_features_independent_of_future_and_other_rows():
    rng = np.random.default_rng(391)
    tags = [
        "letter",
        "ordinary",
        "joint",
        "ridge_letter_change_1_0_1",
        "ridge_letter_history_1_4_10",
        "boost_letter_final_1_0_32",
    ]
    z = rng.normal(size=(3, 4, 6, 3))
    w = np.array([[0, 40, 68, 76], [0, 9, 47, 83], [0, 48, 100, 180]])
    past = np.s_[:1, :2]
    base = dict(score=z, words=w, tags=tags)
    short = dict(score=z[past], words=w[past], tags=tags)
    for fc in FORMS:
        np.testing.assert_allclose(features(base, fc)[past], features(short, fc))
    v = np.array([[0, 0, 1, 2], [0, 1, 2, 2], [2, 2, 2, 2]])[:, :, None]
    ww = np.array([[0, 0, 40, 50], [0, 32, 55, 72], [0, 0, 0, 0]])
    np.testing.assert_array_equal(keep(v, ww)[:, :, 0], [[0, 0, 1, 1], [0, 1, 1, 1], [2, 2, 2, 2]])


def test_folds_never_split_passages():
    raw = [
        dict(PassageID=i, QuestionID=q, PassageEditID=j, sentence2=str(q))
        for i in range(15)
        for q in range(2)
        for j in range(4)
    ]
    result = folds(raw)
    assert (np.bincount(result) == 24).all()
    assert not np.diff(result.reshape(15, 8), axis=1).any()
