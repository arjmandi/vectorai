from dataclasses import replace

import numpy as np
import pytest

from src.velocity_apply import (
    FOUR,
    QWEN,
    STOPS,
    VOCAB,
    budgets,
    charges,
    layer_bill,
    methods,
    optimistic,
    result,
)
from src.velocity_fit import DEPTHS, GRID, PLANS, Path, fit_gates, offers, packed, risks, unpacked


def mock(j):
    rng = np.random.default_rng(j + 143)
    n = 2 + j % 3
    x = rng.normal(size=(n, 36, 13)).astype(np.float16)
    z = np.cumsum(rng.normal(size=(n, 36, 4)), axis=1).astype(np.float32)
    return Path(j, 106, rng.integers(10, 40, n), x, z, z[:, -1] + rng.normal(size=(n, 4)) * 0.01)


@pytest.fixture(scope="module")
def panels():
    records = [mock(j) for j in range(118)]
    gates, tuning = fit_gates(records[:48], records[48:59])
    events = risks(records[59:], gates)
    return records, gates, events, tuning


def test_tuning(panels):
    records, gates, events, rows = panels
    assert len(rows) == len(DEPTHS) * ((len(PLANS) - 1) * len(GRID) + 1)
    assert sum(r["selected"] for r in rows) == len(DEPTHS) * len(PLANS)
    for k in PLANS:
        for i, depth in enumerate(DEPTHS):
            group = [r for r in rows if r["stop"] == depth and r["method"] == k]
            best = min(group, key=lambda r: (r["rmse"], -r["penalty"]))
            assert best["selected"] == 1
            g = gates[k][i]
            assert g.penalty == best["penalty"]
            if k == "change":
                assert best["path_gap"] < 1e-8 and best["compiled_gap"] < 1e-8
            for q, v in zip(records[59:], events[k], strict=True):
                assert len(v) == len(q.length)
    with pytest.raises(ValueError):
        fit_gates(records[:47], records[47:59])
    with pytest.raises(ValueError):
        risks(records[:59], gates)


def test_round_trip(panels):
    records, gates, e, _ = panels
    stored = packed(gates, e)
    models, replayed = unpacked(stored)
    q = records[62]
    for k in PLANS:
        assert np.array_equal(offers(q, gates[k]).scores, offers(q, models[k]).scores)
        for a, b in zip(e[k], replayed[k], strict=True):
            assert np.array_equal(a, b)


@pytest.mark.parametrize("stop", DEPTHS)
def test_no_future_features(stop, panels):
    _, gates, _, _ = panels
    q = mock(131)
    other = mock(134)
    q2 = replace(
        q,
        state=np.concatenate((q.state[:, :stop], other.state[:, stop:]), 1),
        small=np.concatenate((q.small[:, :stop], other.small[:, stop:]), 1),
        final=other.final,
    )
    for group in gates.values():
        idx = DEPTHS.index(stop)
        assert np.array_equal(
            offers(q, group).logits[:, : idx + 1], offers(q2, group).logits[:, : idx + 1]
        )


def test_live_prefix_weight(panels):
    _, gates, events, _ = panels
    q = mock(131)
    tails = budgets(events)
    levels = list(methods(q, gates, tails))
    assert (
        len({r.config.name for r in levels})
        == len(levels)
        == 2 + len(PLANS) * (len(DEPTHS) + 4 * (4 + len(DEPTHS)))
    )
    for r in levels:
        totals = result(q, r)
        assert sum(totals[f"at{i}"] for i in STOPS) == len(q.length)
        if r.config.risk:
            assert r.debit <= r.config.risk + 1e-12
            assert np.array_equal(q.final[r.stop == 36], r.logits[r.stop == 36])
            k, base = optimistic(q, tails[r.config.method][r.config.risk])
            assert totals["exits"] <= k and r.cost.sum() >= base
        for n, t in enumerate(q.length):
            assert QWEN.charge(int(t), q.prefix, 36) == layer_bill(q)[n] * 36 + VOCAB
        if r.config.method in ("full", "tile"):
            assert np.array_equal(
                r.cost, layer_bill(q) * 36 + (FOUR if r.config.method == "tile" else VOCAB)
            )
            continue
        if r.config.kind != "stop":
            assert totals["changed"] <= totals["exits"]
        for j, d in enumerate(r.stop):
            head = VOCAB if d == 36 else 0
            for dep, g in zip(DEPTHS, gates[r.config.method], strict=True):
                if dep > d or (r.config.level and dep != r.config.level):
                    continue
                if g.model is not None:
                    head += sum(w.size for w in g.model.weight)
                if (g.model is None or g.model.shift) and g.method != "history":
                    head += FOUR
            if r.config.method == "history":
                head += FOUR * (r.config.level or min(d, DEPTHS[-1]))
            assert r.cost[j] == d * layer_bill(q)[j] + head


def test_input_validation(panels):
    _, gates, _, _ = panels
    q = mock(130)
    with pytest.raises(ValueError):
        offers(q, gates["history"][:-1])
    with pytest.raises(ValueError):
        replace(q, final=q.final[:, 1:])
    with pytest.raises(ValueError):
        replace(q, length=np.zeros_like(q.length))
    with pytest.raises(ValueError):
        q.inputs(11)
    with pytest.raises(ValueError):
        charges(list(reversed(gates["history"])), True)
