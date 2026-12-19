import numpy as np
import pytest

from src.guava import Bursts, literal
from src.pecan import Draws, rates
from src.switch_paths import FIELDS, components, longest, set_opening


def trace(seed):
    a = np.full((2, 3), seed)
    x = {k: a.copy() for k in FIELDS}
    x["depth"] = np.array([2, 0])
    x["price"] = np.array([[0.4, 0.5, 0], [0.0, 0.0, 0]])
    x["offers"] = np.array([0.3, 0.7])
    return x


def test_preserve_complete_suffix_and_change_first():
    e = trace(7)
    a, full = set_opening(e, np.array([0.21, 0.70]))
    assert a["price"][0].tolist() == [0.21, 0.50, 0.0]
    assert full[0].tolist() == [0.21, 0.50, 0.30, 0.0]
    assert full[1].tolist() == [0.70, 0.0, 0.0, 0.0]
    assert e["price"][0, 0] == 0.4 and e["offers"][1] == 0.7
    with pytest.raises(ValueError):
        set_opening(e, np.array([0.1, -0.9]))


def test_dont_mix_origins_or_depend_on_bids():
    a = trace(1)
    b = trace(2)
    b["depth"][1] = 1
    assert longest([a, b])["raw"][:, 0].tolist() == [1, 2]
    assert longest([a, b], True)["raw"][:, 0].tolist() == [2, 2]
    b["depth"][0] = 1
    assert longest([a, b], True)["raw"][:, 0].tolist() == [1, 2]


def test_hidden_first_request_must_have_a_bid():
    e = trace(2)
    draw = Draws.make(np.arange(2), np.ones((1, 2), int), np.array([2]))
    for first, miss in [(np.array([0.9, 0.05]), False), (np.array([0.1, 0.2]), True)]:
        a, complete = set_opening(e, first)
        seen = draw.visit(rates(complete))
        assert bool((seen > a["depth"]).any()) is miss
        fastest = literal(complete, (complete > 0).sum(1), np.ones(2, int), 2)
        assert np.array_equal(seen, np.bincount([i for i, _, _ in fastest], minlength=2))
        if not miss:
            assert np.array_equal(Bursts.make(a["price"], a["depth"]).tally(2, 2), seen)


def test_same_component_despite_order():
    # solve earns +4. The first path is -1 then +5, the other +2 then +2.
    r = components(np.array([9.0]), np.array([5.0]), np.array([4.0]), np.array([7.0]))
    assert r["allocation"] == 0.5 and r["proposal"] == 3.5 and r["interaction"] == 3
    d = components(np.array([5.0]), np.array([9.0]), np.array([7.0]), np.array([4.0]))
    for k in ("allocation", "proposal", "total"):
        assert d[k] == -r[k]
