from types import SimpleNamespace

import numpy as np
import pytest

from src.halo_grade import KEYS, STEPS, allocate, analyze, record, risk


def sample(n=96):
    p = np.full((n, 8), 0.025)
    loc = np.tile(np.arange(8), (n, 1))
    j = np.zeros(n, dtype=int)
    p[:, 0] = 0.7
    f = np.arange(n) * 0.01
    return p, j, loc, f


def test_opening_laws():
    p, j, order, f = sample()
    np.testing.assert_allclose(risk(p, j, order, f, "missing"), 0.3 + 0.7 * f)
    np.testing.assert_allclose(
        risk(p, j, order, f, "weighted"), 0.7 * f + 0.025 * 2 + 0.025 * 5 * 11
    )
    u = p * 1.3
    np.testing.assert_allclose(risk(u, j, order, f, "missing"), 1 - 0.8 * (1 - f))


def test_ties_and_subsets():
    p, j, order, f = sample()
    policy = {k: np.ones_like(f) for k in KEYS}
    for _, _, pct, ids in allocate(p, j, order, policy):
        assert np.array_equal(ids, np.arange(len(j)) < pct * len(j) // 100)


def test_paired_utility():
    p, j, order, f = sample()
    n = len(p)
    plan = {k: f.copy() for k in KEYS}
    plan["flow"] = 1 - f
    purchases = {(k, v, z): r for k, v, z, r in allocate(p, j, order, plan)}
    book = SimpleNamespace(
        n=n,
        truth=np.ones((n, 16), bool),
        article=np.arange(n) % 48,
        flags=np.ones((n, 4), bool),
        fees=np.ones((n, 8)) * 30,
        score=lambda a, b: {"f1": f, "f1_delta": f - 0.5, "source_delta": np.zeros(n)},
    )
    rows = record(purchases, j, plan, book)
    values, pairs = analyze(rows, draws=100)
    assert len(values) == 2 * len(STEPS) * len(KEYS)
    assert values[0]["reads"] == 8 * (n - 9)
    assert values[0]["f1"] == pytest.approx((f[:9] - 0.5).sum() / n)
    assert all(
        t["difference"] == 0 for t in pairs if t["view"] == "rates" and t["control"] == "word"
    )
    assert all(t["difference"] > 0 for t in pairs if t["view"] == "flow" and t["metric"] == "f1")
    rows[0]["reads"] += 1
    with pytest.raises(ValueError):
        analyze(rows, draws=100)


@pytest.mark.parametrize("bad", [np.nan, -0.1, 1.1])
def test_bad_proposal(bad):
    p, j, order, f = sample()
    f[0] = bad
    with pytest.raises(ValueError):
        risk(p, j, order, f, "missing")
