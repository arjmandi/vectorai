import numpy as np
import pytest

from src.guten import Shelf
from src.guten_bank import CUT, TOP, assemble, capture, detail, restrict, root, validate
from src.guten_clauses import Clauses
from src.guten_clauses import inputs as geometry
from src.guten_estimate import TARGETS
from src.guten_features import PREFIXES, SOURCES, prep
from tests.test_guten_features import inputs


class Fake:
    def extent(self, k, batch):
        return batch.x[:, 0] + batch.x[:, -1]

    def location(self, k, x):
        return {key: x.x[:, :, j] for j, key in enumerate(TARGETS)}


def test_pack():
    spans = np.array([[0, 1], [2, 4], [12, 20], [0, 2], [5, 7]])
    c = Clauses(spans, np.array([0, 0, 0, 0, 1]), np.array([4, 1]), (), np.empty((5, 0)))
    z = assemble((1, 2), c, np.zeros(5), limit=2)
    assert np.array_equal(z["mass"], [[[0.5, 0.5], [1, 0]]])
    assert np.array_equal(z["kept"], [[0.5, 1]])
    assert np.array_equal(z["extent"][0, 0], spans[:2])
    assert np.array_equal(z["extent"][0, 1], [spans[-1], spans[-1]])


def test_separate_calls():
    book = Shelf.build([" ".join(["garden. turn to it now"] * 28)] * 16)
    lib = geometry(book)
    q = ["good day", "garden", "How close?"]
    data = inputs()
    for k in ("cross", "modern", "reader", "whole"):
        data[k + "_work"] = np.ones((3, 20 if k == "whole" else 32, 2), int)
    z, _ = capture(Fake(), lib, q, data)
    for count in PREFIXES:
        sub = restrict(z, "read", count)
        assert not {"raw_cross", "raw_modern"} & set(sub)
        a = prep(data, "read", count)
        r = root(Fake(), a, "read", count)
        d, _ = detail(Fake(), lib, q, a, "reply", count)
        for k, v in (r | d).items():
            assert np.array_equal(sub[k], v)
        assert sub["mass"].shape == (3, count, TOP)
    assert "peak" not in restrict(z, "blind")
    for k in SOURCES:
        assert CUT[k] in ("reply", "blind", "syntax")
    z["shape_reply_mass"][0, 0, 0] = 2
    with pytest.raises(ValueError):
        validate(z, 3)
