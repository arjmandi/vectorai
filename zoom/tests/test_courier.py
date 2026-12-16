from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_recheck import fixture

from src.courier_contract import (
    audit,
    decode,
    independently_padded,
    proposals,
    selection,
    tags,
    validate_lists,
    verify_words,
)
from src.recheck import Plan, Probe, opening_cost
from src.recheck_run import serve


def test_menu():
    name = "decay_48_7_need_last_128_3_65"
    rows = [
        dict(group=k, choice=v, name=label)
        for k, v, label in [
            ("route", "last", name),
            ("all", "all", name),
            ("kind", "decay", name),
            ("cap", 128, name),
            ("kind", "plain", name.replace("decay", "plain")),
        ]
    ]
    method = proposals(rows)
    assert len(method) == 12 and len(selection(rows)) == 8
    for p in method.values():
        assert decode(p.name) == p
    assert method["last_free"] == replace(decode(name), route="free", share=100)
    assert method["transported_original"].probe.depth == 12


def test_text():
    v = SimpleNamespace(passage=0, left=2, right=4, visits=1, tokens=6, rank=1, answer="pe")
    verify_words(["ripe"], [v])
    assert np.array_equal(tags([v]), [[0, 2, 4, 1, 6, 0]])
    with pytest.raises(ArithmeticError):
        verify_words(["sets"], [v])
    q = np.tile(np.arange(8), (12, 1))
    with pytest.raises(ValueError):
        validate_lists(q * 0, q)
    with pytest.raises(ValueError):
        validate_lists(q, q * 0)


def pad(lengths, size):
    from math import ceil

    return sum(
        len(x) * 8 * ceil(x.max() / 8)
        for x in np.array_split(np.sort(lengths), np.arange(size, len(lengths), size))
    )


@pytest.mark.parametrize("seed", range(24))
def test_ledger(seed):
    a, c, y, f, g = fixture(seed, 67)
    p = Probe("plain", 48, 12 if seed % 3 else 7)
    mode = ("paired", "last", "score", "free")[seed % 4]
    k = Plan(p, "need", mode, 256, 3, 65 if mode == "last" else 100)
    orders = []

    def record(i, j, response, cost):
        padded = pad(cost, 32)
        assert independently_padded(cost, 32) == padded
        orders.append((i, j, response, cost, padded))
        return response, cost

    s = serve(
        a,
        k,
        lambda i, j, p: record(i, j, y, opening_cost(c, p)),
        lambda i, j: record(i, j, f[i, j], c.full[i, j]),
        lambda *v: g.random((c.n, 8)),
        lambda h: g.dirichlet(np.ones(4), len(h)),
    )
    n = 67
    ids = g.permutation(n * 8).reshape(n, 8)
    d = np.empty(n * 8, int)
    d[ids] = a["lengths"]
    text = np.column_stack(
        [
            ids[c.r, s.pick],
            s.quote,
            1 + s.visited.sum(1),
            s.initial + (c.full * s.visited).sum(1),
            s.pick,
        ]
    ).astype(int)
    padded = sum(v[-1] for v in orders)
    log = dict(
        reads=text[:, 3].sum(),
        pairs=text[:, 3].sum(),
        tokens=text[:, 4].sum(),
        raw=text[:, 4].sum(),
        layers=s.layers.sum(),
        padded_layers=padded * 12 - (12 - p.depth) * orders[0][-1],
        padded=padded,
        waves=len(orders),
        opening_tokens=orders[0][-2].sum(),
        opening_padded=orders[0][-1],
        secondary=s.visited.sum(),
        first_full=s.visited[c.r, c.first].sum(),
        chosen_full=s.full_read.sum(),
    )
    latest = ids, a, orders, s
    u = audit(k, latest, text, log, a["question"], d)
    assert np.array_equal(u[:, 1], c.order)
    for key in ("opening_padded", "tokens", "layers", "waves", "pairs", "chosen_full"):
        with pytest.raises(ArithmeticError):
            audit(k, latest, text, {**log, key: log[key] + 1}, a["question"], d)
    with pytest.raises(ArithmeticError):
        audit(k, latest, text, log, a["question"] + 1, d)
    text[0, 2] += 1
    with pytest.raises(ArithmeticError):
        audit(k, latest, text, log, a["question"], d)
