"""Independent order-by-order checks, including active ties and empty paragraphs."""

from types import SimpleNamespace

import numpy as np
import pytest

from src.last import CUTS
from src.native import extension
from src.neighbor import (
    COUNTS,
    FIRST,
    INFINITE,
    RULES,
    SCHEDULES,
    Plan,
    calibrate,
    choose,
    exact,
    plans,
    prices,
    ranking,
    score,
    sufficient,
    trace,
    validate,
)


def sample(seed=944, n=249, tie=False, marker=True):
    rng = np.random.default_rng(seed)
    width = rng.integers(0, 9, n)
    g = np.r_[0, np.cumsum(width)].astype("i")
    v = 11
    slot = rng.integers(0, v, g[-1], dtype="i")
    bit = rng.integers(0, 256, (g[-1], 3), dtype="B")
    amp = rng.uniform(0, 0.1, size=g[-1]).astype("f")
    shift = rng.uniform(-0.02, 0.02, size=g[-1]).astype("f")
    a = rng.normal(size=32).astype("f")
    center = rng.integers(-2, 4, (v, 32)).astype("f") / np.float32(8)
    z = rng.normal(0, 0.1, (n, 32)).astype("f") if marker else np.empty(0, "f")
    table = rng.normal(size=(3, 256, 32)).astype("f")
    bias = rng.random(n)
    if tie:
        amp.fill(0)
        shift.fill(0)
        bias.fill(0)
        z.fill(0)
        center.fill(0)
    args = (g, slot, v, bit, amp, shift)
    data = SimpleNamespace(center=center, slope=a, marker=z, bias=bias, table=table)
    record = extension("neighbor").Record(*args)
    old = extension("last").Signs(*args)
    full = old.read(np.arange(n, dtype="i"), center, a, z, bias, table)
    cheap = ranking(full + rng.normal(0, 0.04, n)) if not tie else ranking(full)
    return args, record, data, full, cheap


def literal(args, q, address, plan, first=False):
    end, slot, _, bit, amp, shift = args
    visits = set()
    y = 0.0
    for j in range(32):
        h = max(0.0, float(q.marker[address, j])) if q.marker.size else 0.0
        edges = sorted(range(end[address], end[address + 1]), key=lambda e: -q.center[slot[e], j])
        band = max(h, float(q.center[slot[edges[0]], j])) if edges else h
        t = plan.initial if first else plan.t
        for position, e in enumerate(edges):
            c = q.center[slot[e], j]
            threshold = (
                position + 1
                if plan.rule == "rank"
                else ((h if plan.rule == "live" else band) - float(c)) * 65536
            )
            if threshold > t:
                break
            visits.add((e, j))
            delta = np.float32(0)
            for i, index in enumerate(bit[e]):
                delta += q.table[i, index, j]
            v = c + (amp[e] * delta + shift[e] * q.slope[j])
            h = max(h, float(v))
        y += h
    return y / 32 + q.bias[address], visits


@pytest.mark.parametrize("marker", [False, True])
@pytest.mark.parametrize("rule,t", [("rank", 3), ("live", 0), ("live", 1024), ("band", 8672)])
def test_points(rule, t, marker):
    args, r, q, full, cheap = sample(marker=marker)
    ids = cheap[:14]
    path = trace(r, ids, q)
    plan = Plan(rule, 0, 8, t)
    vals, pairs, touched = path.point(RULES.index(rule), t)
    np.testing.assert_array_equal(path.point(RULES.index(rule), INFINITE - 1)[0], full[ids])
    for i, g in enumerate(ids):
        x, use = literal(args, q, g, plan)
        assert vals[i] == x <= full[g]
        assert pairs[i] == len(use)
        assert touched[i] == len({e for e, _ in use})


@pytest.mark.parametrize("tie", [True, False])
def test_exact_order_theorem(tie):
    args, r, q, full, cheap = sample(tie=tie)
    ids = cheap[:234]
    path = trace(r, ids, q)
    order = ranking(full)
    need = path.need(order[:97], full)
    rate = prices(need)
    asks = []
    for i, method in enumerate(RULES):
        for j, (u, a) in enumerate(SCHEDULES):
            for risk in rate[i, j]:
                t = int(min(risk, INFINITE - 1))
                asks.extend([Plan(method, u, a, t), Plan(method, u, a, max(t - 1, 0))])
    ranks, work = score(path, asks)
    wide = np.diff(args[0])[ids]
    ok, enough = validate(work[None], ranks[None], order[None, :32], need[None], asks, wide[None])
    assert np.array_equal(ok, exact(ranks[None], order[None, :32]))
    assert np.all(~enough | ok)
    if tie:
        assert np.all(enough)
        assert np.all(ok)


def test_absent_best():
    _, r, q, full, _ = sample()
    truth = ranking(full)
    p = trace(r, truth[1:235], q)
    raw = p.need(truth, full)
    assert np.all(raw == INFINITE)
    assert np.all(prices(raw) == INFINITE)
    with pytest.raises(ValueError):
        calibrate(np.broadcast_to(raw, (749, *raw.shape)))


@pytest.mark.parametrize("method,t", [("rank", 5), ("live", 4034), ("band", 16384)])
def test_second_round_work(method, t):
    args, record, q, full, cheap = sample()
    problem = trace(record, cheap[:234], q)
    plan = Plan(method, 3, 3, t)
    ids, cost = score(problem, [plan])
    rows = {g: literal(args, q, g, plan, True) for g in cheap[:234]}
    union = set()
    answers = []
    for i, (k, m) in enumerate(zip(CUTS, FIRST, strict=True)):
        chosen = sorted(cheap[:m], key=lambda g: (-rows[g][0], g))[: (3 * k + 1) // 2]
        new = {g: literal(args, q, g, plan) for g in chosen}
        result = sorted(chosen, key=lambda g: (-new[g][0], g))[:k]
        answers.extend(result)
        total = set.union(*(rows[g][1] for g in cheap[:m]))
        total.update(set.union(*(w[1] for w in new.values())))
        union.update(total)
        assert cost[0, i, 1] == len(total)
        assert cost[0, i, 2] == len({e for e, _ in total})
        assert cost[0, i, 3] == len(union)
        assert cost[0, i, 4] == len({e for e, _ in union})
        assert cost[0, i, 8] == sum(new[g][0] == full[g] for g in result)
    np.testing.assert_array_equal(ids[0], answers)


def test_prices_and_selection():
    raw = np.full((749, 3, 4, 3), 140, dtype=int)
    raw[:, :, 0] = 330
    raw[:6, :, :, 1] = INFINITE
    p = prices(raw)
    assert np.all(p[6, :, 1] == 560)
    assert np.all(p[0, :, :, 1] == INFINITE)
    rows = calibrate(raw)
    menu = plans(rows)
    assert len(rows) == 117 and len(menu) == 39
    assert np.all(sufficient(raw, menu)[6:])
    stats = np.full((749, len(menu), 3, len(COUNTS)), 7, "i")
    stats[:, 1, :, 1] = 6
    table, selected = choose(rows, stats)
    assert len(table) == 117 and len(selected) == 57
    assert selected[0]["u"] == 3 and selected[0]["r"] == 2
    assert selected[2]["u"] == selected[4]["u"] == 0


@pytest.mark.parametrize("fields", [("bad", 0, 8, 1), ("live", 0, 8, -1), ("rank", 1, 2, 3)])
def test_check_plan(fields):
    with pytest.raises(ValueError):
        Plan(*fields)


def test_invalid_access():
    args, r, q, full, cheap = sample()
    with pytest.raises(ValueError):
        trace(r, cheap[[1, 1]], q)
    with pytest.raises(ValueError):
        trace(r, np.array([len(full)]), q)
    path = trace(r, cheap[:234], q)
    with pytest.raises(ValueError):
        path.need(ranking(full)[:96], full)
    with pytest.raises(ValueError):
        path.need(ranking(full), full + 1)
    with pytest.raises(ValueError):
        extension("neighbor").Record(*(args[:-1] + (args[-1][1:],)))
    with pytest.raises(ValueError):
        path.run(np.zeros((1, 4), dtype="i"))
