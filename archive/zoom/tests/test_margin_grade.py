from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import linprog

from src.margin import MODELS, plan
from src.margin_grade import grade, lower, totals


def test_lottery_envelope():
    rng = np.random.default_rng(42)
    w = np.sort(rng.integers(10, 160, size=(100, 4)), axis=-1).astype(float)
    y = rng.normal(size=w.shape)
    w[::2, 1] = w[::2, 0]
    t = rng.uniform(w[:, 0], w[:, 3])
    t[:10] = w[:10, 0]
    t[11:20] = w[11:20, 3]
    target = lower(w, y, t)
    for k in range(len(t)):
        ref = linprog(y[k], w[k : k + 1], t[k : k + 1], np.ones((1, 4)), np.ones(1))
        assert ref.success and abs(ref.fun - target[k]) < 1e-8
    with pytest.raises(ValueError):
        lower(w, y, w[:, 0] - 1)


def test_scoring_charges_original_when_input_matches():
    rng = np.random.default_rng(5)
    n = 48
    lns = rng.integers(39, 180, (n // 8, 8))
    y = dict(lengths=lns, question=np.full(n // 8, 11))
    x = rng.normal(size=(lns.sum(), 2))
    p = np.r_[0, np.cumsum(lns.ravel())]
    cuts = plan(y, x, p)
    gold = np.arange(n) % 8 == 0
    z = rng.random((n, 4))
    delta = z[:, 3:] - z[:, :3]
    data = dict(
        source=gold,
        grade=z,
        harm=np.maximum(0.0, delta),
        article=np.arange(n) // 8,
        same=np.zeros((n, 3), bool),
        hidden=np.zeros((n, 3), bool),
    )
    pred = dict.fromkeys(MODELS, np.zeros((n, 3)))
    err, bill = totals(cuts, data, pred)
    cal, paid, _ = grade(err, bill, draws=35)
    assert len(cal) == len(MODELS)
    report = {(x["name"], x["price"]): x for x in paid}
    for t in (64, 96, 128):
        r = report[str(t), -1.0]
        assert r["nfull"] == np.sum(lns[:, 0] <= t)
        assert r["n" + str(t)] + r["nfull"] == n // 8
    for name in MODELS:
        assert report[name, 0.0]["nfull"] == n // 8
        assert report[name, 1.0 / 4096]["answer"] == report["64", -1.0]["answer"]
    with pytest.raises(ValueError):
        grade(err[:-1], bill, draws=22)
    with pytest.raises(ValueError):
        grade(err, bill + bill[-1:], draws=22)
    with pytest.raises(ValueError):
        grade(err, [dict(bill[0], bill=0)] + bill[1:], draws=22)
    assert np.array_equal(replace(cuts, index=cuts.index.copy()).same, cuts.same)
