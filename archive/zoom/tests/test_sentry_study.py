from dataclasses import replace

import numpy as np
import pytest

from src.sentry_study import Path, evaluate, plans, train


def batch(seed, n):
    rng = np.random.default_rng(seed)
    x = rng.random((n, 7))
    y = np.zeros((n, 8), int)
    y[:, :7] = x < 0.1
    return Path(x, y, np.broadcast_to(np.arange(1, 9), (n, 8)))


@pytest.mark.parametrize("seed", range(16))
def test_public_metrics(seed):
    a, b, c = batch(seed, 12), batch(seed + 2, 37), batch(seed + 3, 103)
    curve = train([a, b])
    opt, rows = plans(curve, 103, True)
    base = next(r for r in rows if r["chosen"])
    assert base["dynamic"] >= max(r["fixed"] for r in rows) - 1e-8
    assert curve.n == 49 and len(rows) == 7 and len(opt) == 8
    for p, x in evaluate(c, opt, seed, dict(fee=100 * c.costs)):
        assert p["work"] <= 824 + 1e-9 and p["realized_work"] == sum(x.completed + 1)
        assert p["fee"] == pytest.approx(p["work"] * 100)
        assert p["failure"] <= p["bound"] + 1e-10
        assert p["wrong"] <= p["expected_limit"] + 1e-10
        if p["policy"] == "dynamic":
            assert p["trigger_mass"] == 0 and base["dynamic"] == p["forecast"]
    control = train([a.depths(), b.depths()])
    assert len(control.cut) == 8 and control.wrong[0] == control.saved[0] == 0


def test_no_free_iteration():
    a = batch(9, 8)
    with pytest.raises(ValueError):
        replace(a, costs=np.flip(a.costs, axis=1))
    with pytest.raises(ValueError):
        replace(a, score=a.score[:, :1])
