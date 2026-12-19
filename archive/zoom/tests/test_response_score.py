import numpy as np
import pytest

from src.response_audit import SOURCES, WRITE
from src.response_display import methods
from src.response_score import choices, fixed_pairs, groups, paired, rate


def test_only_one_component_changes():
    menu = methods()
    labels = [s.name() for s in menu]
    g = groups(labels)
    assert len(g["control"]) == 3
    assert {menu[i].writer for i in g["direct"]} == set(SOURCES)
    assert {menu[i].address for i in g["direct"]} == {"draw33"}
    seen = set()
    for purpose, x, y in fixed_pairs():
        a, b = menu[x], menu[y]
        assert a.format == b.format == "packed"
        if purpose == "projection":
            assert a.writer != b.writer and b.writer in {"hidden", "q", "v"}
        else:
            assert sum(getattr(a, k) != getattr(b, k) for k in ("writer", "reader", "address")) == 1
        if purpose == "reader":
            assert b.reader == "direct"
            seen.add((a.writer, a.address, a.reader))
    assert len(seen) == len(SOURCES) * len(WRITE) * 22


def test_same_draw_for_the_entire_title():
    owner = np.repeat(np.arange(4), [3, 4, 5, 8])
    q = paired(owner, "questions")
    b = paired(owner, "books")
    np.testing.assert_allclose(q.sum(1), 1)
    np.testing.assert_allclose(b.sum(1), 1)
    for k in range(4):
        np.testing.assert_allclose(q[:, owner == k].sum(1), (owner == k).mean())
        assert (np.ptp(b[:, owner == k], axis=1) == 0).all()
    assert (b[1:, 0] == 0).any()


def test_selection_repeated_and_matched():
    w = paired(np.array([0, 0, 1, 1]), "books")
    y = np.array([[0, 1], [0, 1], [1, 0], [1, 0]], dtype="d")
    r = choices(y, ["a", "b"], {"both": np.arange(2), "a": [0]}, w)
    assert r["both"][0] == "a"
    e = rate(r["both"][1], r["a"][1], 3)
    assert e["delta_pp"] == 0 and e["wins"] > 1000
    assert e["family_lo_pp"] <= e["lo_pp"] <= e["hi_pp"] <= e["family_hi_pp"]
    with pytest.raises(ValueError):
        rate(np.ones(100), np.zeros(100))
