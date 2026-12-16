import numpy as np
import pytest

from src.enumeration import Request
from src.enumeration_addresses import Surface
from src.revision_area import METHODS, Menu
from src.revision_cache import pack, priorities, restore, save


def test_serial(tmp_path):
    s = Surface.from_request(Request(("who",), ("Eva", "meets", "Lucas")))
    names = ("lucas", "eva")
    addr = s.convert([(2, 3), (0, 1)])
    a = Menu(names, addr, np.array([0.6, 0.33]), 0.19)
    b = Menu(names, addr, np.array([0.58, 0.2]), 0.26)
    c = Menu((), (), np.empty(0), 0.7)
    path = tmp_path / "responses.npz"
    save(path, "key", pack([a, c], [b, c]))
    with np.load(path, allow_pickle=False) as t:
        assert str(t["index"]) == "key"
        xn, yn = restore(t, [s, s])
    assert xn[0].value() == a.value()
    assert xn[0].names == names
    assert yn[0].addresses == addr
    assert np.array_equal(yn[0].p, b.p)
    assert yn[1].value() == c.value()
    with pytest.raises(ValueError):
        pack([a], [c])


def test_ranks():
    data = {name: np.zeros(13) for name in METHODS}
    data["gap"][-1] = -np.inf
    ids = np.arange(12, -1, -1)
    out = priorities(data, ids)
    assert np.array_equal(out["gap"], np.r_[ids[1:], 12])
    assert np.array_equal(out["value"], ids)
    data["signed"][3] = np.nan
    with pytest.raises(ValueError):
        priorities(data, ids)
