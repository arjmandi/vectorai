from copy import deepcopy

import numpy as np
import pytest

from src.folio_score import (
    aggregate,
    charges,
    check_trace,
    choice,
    diagnose,
    local_average,
    posterior,
    summarize,
)


def four():
    a = np.array([[4, 2, -3, 1], [0.0, 3, 7, 5], [0.0, 3, 3, 7], [1, 1, 1, 1]])
    b = np.array([[4, 2, -3, 1], [0.0, 3, 7, 9], [0.0, 5, 3, 1], [1, 1, 1, 1]])
    g = np.array([0, 2, 1, 0])
    h = np.array([True, False, True, True])
    return a, b, g, h


def test_grade():
    a, b, g, h = four()
    d = choice(a, b, g, h)
    assert (d["correct"], d["same"], d["fixed"], d["lost"], d["hard_correct"], d["hard_n"]) == (
        3,
        2,
        1,
        1,
        2,
        3,
    )
    ref = np.exp(b)
    ref /= ref.sum(1, keepdims=True)
    act = np.exp(a)
    act /= act.sum(1, keepdims=True)
    assert np.isclose(d["tv"], 0.5 * np.abs(ref - act).sum())
    assert np.isclose(d["kl"], (ref * np.log(ref / act)).sum())
    assert np.isclose(d["nll"], -np.log(act[np.arange(4), g]).sum())
    assert choice(b, b, g, h)["kl"] == 0
    np.testing.assert_allclose(posterior(1.0e5 + a), posterior(a))
    with pytest.raises(ValueError):
        choice(a, b, g + 3, h)
    with pytest.raises(ValueError):
        posterior(np.zeros((1, 5)))


def tiny():
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm.models.qwen3")
    old = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        from test_folio_trial import model_and_data

        from experiments.folio_trial import recipes
        from src.folio_run import run

        net, _, pair = model_and_data()
        return run(net, pair, 48, recipes(48, False), 3, chunk=128, tile=64, show=False)
    finally:
        mx.set_default_device(old)


def test_integrity():
    x = tiny()
    body = check_trace(x)
    assert len(body) == 13
    y = deepcopy(x)
    y["calls"][0]["seconds"] = 0
    with pytest.raises(ValueError):
        check_trace(y)
    y = deepcopy(x)
    y["calls"][16]["name"] = "bad"
    with pytest.raises(ValueError):
        check_trace(y)
    y = deepcopy(x)
    y["writer"]["probes"] += 1
    with pytest.raises(ValueError):
        check_trace(y)
    y = deepcopy(x)
    y["trace"].pop()
    with pytest.raises(ValueError):
        diagnose(y, 3)
    rows = diagnose(x, 3)
    assert len(rows) == 11
    full = local_average([r for r in rows if r["name"] == "full"])
    assert full["joint"] == full["rate"] == full["log_mass"] == 0
    assert all(r["n"] == 12 * 8 * 3 for r in rows)
    panel = summarize(x, {0: (0, 1), 1: (3, 0), 2: (1, 1)}, [0, 1, 2])
    assert len(panel) == 13
    compare = charges(panel)
    assert len(compare) == 13
    native = next(r for r in compare if r["name"] == "native")
    assert native["agreement"] == native["ratio"] == native["total_ratio"] == 1
    assert native["crossover"] == ""
    with pytest.raises(ValueError):
        aggregate([panel[0], panel[0]])


def test_amortization():
    def row(name, idx, setup, seconds, bytes_):
        return dict(
            article=idx,
            name=name,
            bill=setup,
            serve=seconds,
            bytes=bytes_,
            n=2,
            hard_n=0,
            hard_correct=0,
            same=1,
            fixed=0,
            lost=0,
            nll=0.4,
            kl=0,
            tv=0.1,
            regret=0.2,
            kept=7,
            correct=1,
        )

    group = [
        r for i in [3, 5] for r in [row("native", i, 12, 10, 200), row("compact", i, 22, 6, 40)]
    ]
    x = next(k for k in charges(group) if k["name"] == "compact")
    assert x["books"] == 2 and x["accuracy"] == 0.5
    assert x["wall"] == 56 and x["ratio"] == 5
    assert x["extra_write"] == 20
    assert x["crossover"] == 5
