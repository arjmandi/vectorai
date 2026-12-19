from dataclasses import replace

import numpy as np
import pytest

from src.velocity_apply import FOUR, VOCAB, layer_bill
from src.velocity_fit import DEPTHS, PLANS, RISKS, Path, fit_gates, offers, risks
from src.velocity_risk import Tail
from src.velocity_window import (
    LIVE,
    Service,
    calibrate,
    compare_row,
    individual,
    rebuild,
    replay,
    stage_bill,
    tile_cost,
)


@pytest.fixture(scope="module")
def panels():
    rng = np.random.default_rng(855)
    records = []
    for j in range(118):
        n = 2 + j % 4
        x = rng.normal(size=(n, 36, 7)).astype(np.float16)
        z = np.cumsum(rng.normal(size=(n, 36, 4)), axis=1).astype(np.float32)
        records.append(Path(j, 75, rng.integers(10, 56, n), x, z, z[:, -1] * 1.1))
    gates, _ = fit_gates(records[:48], records[48:59])
    events = risks(records[59:], gates)
    return records, gates, events


def test_rebuild(panels):
    qs, g, ref = panels
    data, audit = calibrate(qs[59:], g, ref)
    assert len(audit) == len(PLANS) * 59 * len(RISKS)
    for r in audit:
        assert r["prefix"] <= r["first"] <= r["any"] <= r["n"]
        assert max(r["scores"], r["logits"], r["max_wrong"]) < 1e-10
        assert r["letters"] == r["coverage"] == 0
    for spec in LIVE:
        table = rebuild(data, spec)
        for q in qs[:5]:
            mdl = g[spec.method]
            row, debit = replay(q, spec, mdl, table)
            assert len(row) == len(q.length)
            assert 0 <= debit <= spec.risk + 1e-15
            assert np.all(tile_cost(q) == layer_bill(q) * 36 + FOUR)
            for x in row:
                assert compare_row(x, x) == (0, 0, 0)
                assert x["mac"] > 0
                with pytest.raises(ArithmeticError):
                    compare_row(x, dict(x, stop=-1))
                with pytest.raises(ValueError):
                    compare_row(x, dict(x, logits=[]))
    with pytest.raises(ValueError):
        rebuild(dict(data, sizes=np.zeros(59, int)), LIVE[0])
    with pytest.raises(ValueError):
        calibrate(qs[58:], g, ref)


@pytest.mark.parametrize("method", list(PLANS))
def test_offers(method, panels):
    qs, g, _ = panels
    a = individual(qs[1], g[method])
    b = offers(qs[1], g[method])
    np.testing.assert_allclose(a.logits, b.logits, atol=1e-9)
    np.testing.assert_allclose(a.scores, b.scores, atol=1e-9)
    with pytest.raises(ValueError):
        individual(qs[1], g[method][:-1])


def test_skip_closed(panels):
    _, g, _ = panels
    spec = LIVE[1]
    gates = g[spec.method]
    assert stage_bill(gates, 36, 0) == VOCAB
    assert stage_bill(gates, 36, 8) == VOCAB + 8 * FOUR
    assert stage_bill(gates, 12, 1) == FOUR
    with pytest.raises(ValueError):
        stage_bill(gates, 12, 2)
    with pytest.raises(ValueError):
        stage_bill(gates, 36, 2)
    with pytest.raises(ValueError):
        Service(spec, g["pair"], None, 1)
    with pytest.raises(ValueError):
        replace(spec, kind="ordered")
    table = Tail.from_stories([[-np.inf]] * 59, 0.01)
    live = Service(spec, gates, table, 5)
    assert live.possible()
    for _ in range(3):
        assert live.offer(0)
        live.advance(DEPTHS[0])
    assert not live.possible()
    with pytest.raises(ArithmeticError):
        live.check()
    for _ in range(2):
        live.advance(36)
    assert live.check() == 0.01
    with pytest.raises(IndexError):
        live.possible()
