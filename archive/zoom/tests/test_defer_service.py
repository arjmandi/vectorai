from collections import Counter

import numpy as np
import pytest

from experiments.defer_live import orders
from src.defer import FAMILIES, Policy, fixed
from src.defer_service import compare, method, schedule
from src.guten_service import Components, Index
from tests.test_guten_service import Model, Neural, Question, book


def variable():
    return [Policy(k, 1, 8, 6) for k in FAMILIES]


def test_balanced_sequence():
    settings = schedule(variable())
    values = list(orders(list(range(60)), settings))
    assert sorted(k for k, _ in values) == list(range(60))
    for k in range(0, 60, 15):
        seq = [v for _, v in values[k : k + 15]]
        assert all(Counter(col) == Counter(list(settings)) for col in zip(*seq, strict=True))
    with pytest.raises(ValueError):
        list(orders(list(range(61)), settings))


@pytest.mark.parametrize("queries", [["Where is find4?"], ["Where is find4?", "Tell me why."]])
def test_service(queries):
    engine = Question()
    c = Components(engine, Neural("reader"), Model(), 2)
    index = Index.open(*book())
    settings = schedule(variable())
    received = {k: method(p, c, index, queries) for k, p in settings.items()}
    audits, outcomes = compare(received, variable())
    assert len(audits) == 5 and all(v["verified"] == len(queries) for v in audits)
    assert outcomes["displays"] == 0 and engine.counter == len(queries) * 15
    for k, v in received.items():
        stats = v.stats
        assert stats["seconds"] > 0
        assert stats["reply"] + stats["syntax"] == np.count_nonzero(v.inputs["expanded"])
        assert stats["tokens"] == v.inputs["work"][:, :, 0].sum()
        if k.startswith("fixed"):
            assert stats["pairs"] == int(k[5:]) * len(queries)
    assert received["fixed0"].stats["tokens"] == 0
    assert received["fixed0"].stats["model"] == 0
    deep = method(fixed(32), c, index, queries)
    assert deep.stats["output"] == received["bounded"].stats["output"]
    assert np.array_equal(deep.inputs["gain"], received["bounded"].inputs["gain"])
