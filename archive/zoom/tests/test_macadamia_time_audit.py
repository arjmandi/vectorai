import numpy as np
import pytest

from src.cashew import bill
from src.macadamia_time import MAIN
from src.macadamia_time_audit import clocks, difference, number, visible


def test_two_cost_conventions():
    h = bill(240, 8) + 256
    row = dict(
        policy=MAIN.key,
        mode=MAIN.mode,
        index="eager",
        family="adaptive",
        n=17,
        docs=8,
        tokens=240,
        outer=2.2,
        inner=2.0,
        internal=1.5,
        setup=0.5,
        reopen=0.1,
        build=0.4,
        outer_setup=0.6,
        outer_service=1.6,
        index_bytes=h + 1000,
        context_bytes=h,
        calls=13,
        active=580,
        padded=640,
        proposals=17,
    )
    assert clocks(row, MAIN, 17, 8)["outer"] == 2.2
    for changed in (
        dict(service=4.0, inner=3.0),
        dict(outer=2.1),
        dict(context_bytes=0),
        dict(padded=10),
        dict(index="plain"),
        dict(outer_setup=0.4, outer_service=1.8),
    ):
        with pytest.raises(ValueError):
            clocks(dict(row, **changed), MAIN, 17, 8)
    assert [number(k) for k in ("3", "4.1", "plain")] == [3, 4.1, "plain"]


def test_repeated_string_at_wrong_source_is_a_change():
    u = dict(ids=np.arange(8)[None], tags=np.array([[0, 1, 2, 0, 0, 0]]))
    v = dict(ids=u["ids"], tags=np.array([[1, 1, 2, 1, 129, 1]]))
    docs = [" a b"] * 8
    a, b = visible(u, docs, 1), visible(v, docs, 1)
    assert a == b == ["a"]
    m = dict(padded=0, index_bytes=258, outer=1.5)
    y = difference(MAIN, m, dict(m, padded=160), u, v, a, b)
    assert y["text"] == 0 and y["source"] == y["address"] == y["active"] == 1
    assert y["delta_padded"] == 160
    with pytest.raises(ValueError):
        visible(dict(u, tags=np.array([[1, 1, 2, 0, 0, 0]])), docs, 1)
