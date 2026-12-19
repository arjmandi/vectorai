from itertools import product

import numpy as np
import pytest

from experiments.mass_center_grade import FIELDS, scope_panel
from experiments.mass_center_read import process
from src.mass_center import (
    GRID,
    RECORDS,
    average,
    center,
    difference,
    gradient,
    menus,
    movement,
    oracle,
    radii,
    trial,
)
from src.response_audit import BINS, CAP
from src.scope_pair_compact import METHODS
from src.tangent import Memory


def test_key_mean_is_the_unique_translation_with_zero_derivative_at_zero():
    k = np.array([[0.0, 2.0], [3.0, 5.0]])
    b = np.log([2.0, 1.0])
    u = center(k, b)
    np.testing.assert_allclose(u, [-1.0, -3.0])
    np.testing.assert_allclose(center(k + u, b), 0, atol=1.0e-14)
    v = np.array([4.3, -1.7])
    np.testing.assert_allclose(center(k + v, b + 1.6) + v, u)
    # A query-independent shift within one book changes which book wins.
    q = np.array([1.0, 0.0])
    a = np.exp(k @ q + b)
    aa = np.exp((k + u) @ q + b)
    np.testing.assert_allclose(a / a.sum(), aa / aa.sum())
    assert a.sum() > 15.0 > aa.sum()


def test_literal_centering_audits_direct_and_nonexponential_tables():
    rng = np.random.default_rng(1285)
    q = np.vstack((rng.normal(size=(6, 4)), np.zeros(4), np.full(4, 42.0)))
    k, v = rng.normal(size=(15, 4)), rng.normal(size=(15, 5))
    b = rng.normal(size=15)
    out, a = trial(
        q, Memory(k, b, v), 1234, {"direct": None, "rough": 1 / (1 + np.linspace(0, CAP, BINS))}
    )
    assert len(a) == 4 and out.shape == (4,)
    for r in a:
        assert r["terms"] == 120 and r["mass"] < 1.0e-10 and r["normalized"] < 1.0e-10
        assert r["vector"] < 1.0e-10 and r["gap"] < 1.0e-10
        assert r["kl"] == "" if r["solver"] == "rough" else r["kl"] < 1.0e-10


def test_two_pooling_conventions_and_correct_normalization():
    q = np.array([[2.0, -3.0], [4.0, 5.0], [-1.0, 2.0]])
    ptr = np.array([0, 2, 3])
    u = np.eye(2)
    a = movement(q, ptr, u, True)
    b = movement(q, ptr, u, False)
    np.testing.assert_allclose(a[0], np.array([[3, 1], [-1, 2]]) / np.sqrt(2))
    np.testing.assert_allclose(b[1], a[0] * [[2], [1]])
    with pytest.raises(ValueError):
        average(q, np.array([0, 3, 3]))


def test_radius_is_attained_and_common_translation_cancels():
    rng = np.random.default_rng(983401)
    q = rng.normal(size=(3, 3, 8))
    y = np.array([[1, 0], [0, 2], [2, 1]])
    keep = np.ones(3, bool)
    scores = rng.normal(size=(2, 3, 3))
    for t in (1, 2):
        d = difference(scores, y, keep)
        g = gradient(q, y, keep, t, 2)
        r = radii(d, g)
        u = -d[:, None] * g / (2 * np.sum(g * g, axis=1, keepdims=True))
        np.testing.assert_allclose(r, np.linalg.norm(np.c_[u, -u], axis=1))
        z = np.einsum("ijk,ik->ij", q, u) * t / 4
        np.testing.assert_allclose(difference(scores + z, y, keep), d)
        delta = np.stack((z, -z))
        np.testing.assert_allclose(difference(scores + delta, y, keep), 0, atol=1.0e-14)
        np.testing.assert_allclose(difference(scores + 0.9 * delta, y, keep), 0.1 * d, atol=1.0e-14)
        np.testing.assert_allclose(
            difference(scores + 1.1 * delta, y, keep), -0.1 * d, atol=1.0e-14
        )


def test_ties_unmovable_directions_and_near_cancellation():
    d = radii(np.array([1.0, 0.0, 0.0]), np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]]))
    assert np.isinf(d[0]) and d[1] == d[2] == 0
    s = np.array([[[1.0e20, 1.0e20, 0.0]], [[0.0, 1.0, 0.0]]])
    assert difference(s, np.array([[0, 1]]), np.ones(1, bool))[0] == 1.0


def test_shared_and_side_specific_answer_key_ceilings():
    right = np.array(list(product([False, True], repeat=4)), bool).T.reshape(2, 2, 16)
    a, b = oracle(right)
    for j in range(16):
        assert a[j] == any(right[k, :, j].all() for k in range(2))
        assert b[j] == any(
            right[k, 0, j] and right[other, 1, j] for k, other in product(range(2), repeat=2)
        )
    assert a.sum() == 7 and b.sum() == 9
    ok = np.zeros((2, len(RECORDS), 2, 2, 2), bool)
    ok[0, RECORDS.index(GRID[0]), 0, 0, :] = True
    ok[1, RECORDS.index(GRID[1]), 1, 1, :] = True
    ok[0, 0, 0, :, 1] = True
    names, out = menus(ok)
    assert out[names.index(("union", "grid", "union", 12))].tolist() == [
        [False, False],
        [True, True],
    ]
    assert out[names.index(("union", "combined", "union", 144)), 0].tolist() == [False, True]
    assert not out[names.index(("stored", "grid", "1", 3))].any()


def test_all_headers_across_all_readings_without_real_answers():
    rng = np.random.default_rng(3454)
    ptr = np.cumsum([0] + [1, 2, 3, 4] * 5)
    q = rng.normal(size=(ptr[-1], 384))
    k = rng.normal(size=(5, 32))
    m = Memory(k, rng.normal(size=5), rng.normal(size=(5, 32)))

    def feeds(_h):
        for i, j in product(range(2), range(8)):
            yield i, j, Memory(k + i - j, m.b, m.v), 5, {"direct": None}

    a, trial_rows, pool, _ = process("scope", lambda: (q, ptr, range(8), 2, feeds))
    assert len(trial_rows) == 12 * 2 * 8 * 2 and len(pool) == 12
    x = rng.normal(size=(len(METHODS), 2, 2, 5, 4))
    owner = np.array([0, 0, 1, 1, 2])
    labels = np.array([[1, 0], [0, 1], [2, 1], [1, -1], [0, 0]])
    g = np.array([0, 0, 1, 2, 3])
    report, panel = scope_panel(owner, labels, g, x, x, a)
    assert len(report) == 2 * 36 * 2
    assert panel["size"].tolist() == [2, 1, 1, 1] and panel["passage"].tolist() == [0, 1, 1, 2]
    sums = panel["totals"]
    assert sums.shape == (2, 36, 2, len(FIELDS), 4)
    assert not sums[..., FIELDS.index("both"), 2].any()
    assert not sums[0, :, :, FIELDS.index("assigned_changed")].any()
    assert (sums[..., FIELDS.index("supported_flips"), :].sum(-1) == 3).all()
