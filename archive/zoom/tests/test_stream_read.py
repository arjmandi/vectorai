from types import SimpleNamespace

import numpy as np
import pytest

from src.compass import Packet, Plan, Shared, unit
from src.stream_grade import compare, response, rows_for, summary
from src.stream_read import ARMS, Lexical, Memory, Questions, schedule
from src.water_live import Live


def test_reversal():
    x = list(schedule(41, 32))
    assert len(x) == 82
    assert {i for t, i, m in x[:41]} == set(range(41))
    for (t, i, m), (u, j, v) in zip(x, x[::-1], strict=True):
        assert u == 1 - t and j == i and m == v[::-1] and set(m) == set(ARMS)


def test_timing_pairs():
    data = []
    for b in range(3):
        for t, i, arms in schedule(5, b):
            for mode, key in arms:
                tm = (b + 1) * (2.0 if key == "block08" else 1.0)
                data.append(
                    dict(
                        book=b,
                        trial=t,
                        index=i,
                        input=mode,
                        method=key,
                        seconds=tm + 0.5,
                        encode=0.25,
                        form=0.25,
                        search=tm,
                        opened=2,
                        count=16,
                        score_set=1,
                        score_order=1,
                    )
                )
    counts = dict.fromkeys(range(3), 5)
    result = summary(rows_for(data, counts))
    r = compare(result, list(counts), 2000)
    assert len(r) == 8
    for v in r:
        if v["clock"] == "search":
            assert v["ratio"] == v["lower"] == v["upper"] == 2
        else:
            assert 1 < v["lower"] <= v["ratio"] <= v["upper"] < 2
    for bad in (data[:-1], data + [data[0]]):
        with pytest.raises(ValueError):
            rows_for(bad, counts)


def test_partial_recall_and_same_passage_twice():
    m = SimpleNamespace(
        n=2,
        pairs=[(0, 0), (0, 1), (1, 3)],
        lengths=np.arange(1, 21),
        rows=np.array([0, 0, 1]),
        evid=np.array([0, 0, 1]),
        addr=np.array([1, 4, 5]),
        needed=np.array([2, 1]),
    )
    idx = np.array([np.arange(8), np.arange(8)])
    table = response(m, idx)
    np.testing.assert_array_equal(table, [[1, 1, 1, 36], [0, 0, 0, 36]])
    idx[0, 5] = 12
    assert response(m, idx)[0, 2] == 0.5
    with pytest.raises(ValueError):
        response(m, idx[:1])


def test_lexical():
    docs = ["abc"] * 10 + ["def"] * 4 + ["xyz abc"] * 19
    m = Lexical(docs)
    for q in ["abc xyz", "no words", "def", ""]:
        x = m.serve(q)
        y = m.single(q)
        np.testing.assert_array_equal(x.ids, np.argsort(-y, kind="stable")[:8])
        np.testing.assert_array_equal(x.values, y[x.ids])


def test_no_source_vectors_needed():
    rng = np.random.default_rng(42)
    shared = Shared(
        unit(rng.normal(size=(100, 16))).astype("<f2"),
        np.eye(16, dtype="<f4"),
        np.eye(16, dtype="<f4"),
    )
    ids = rng.integers(0, 100, 132, dtype=np.uint16)
    ptr = np.arange(0, 133, 4)
    plan = Plan.make(ids, ptr, 100, shared.digest(), 16, True)
    packet = Packet.read(
        plan.write("tilt", 4, rng.normal(size=(33, 8)), np.zeros(33), np.ones(33)), shared
    )
    original = Live(shared, packet)
    compact = Memory(shared, packet)
    q = SimpleNamespace(encode=lambda x: ids[:22], project=lambda x: shared.table[x])
    a = original.form(q.project(q.encode("")), q.encode(""))
    ref = original.index.search(*a.arrays(), 8, -1, False)
    first = None
    for u, v in ARMS[:-1]:
        res = compact.serve(q, "", u, v)
        np.testing.assert_array_equal(ref["ids"], res.ids)
        np.testing.assert_array_equal(ref["values"], res.values)
        if first:
            first.match(res)
        first = res
    with pytest.raises(ValueError):
        compact.serve(q, "", "unknown", "post4")
    with pytest.raises(ValueError):
        Questions.project(SimpleNamespace(model=None), ids)
