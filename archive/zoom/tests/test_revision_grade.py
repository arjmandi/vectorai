import numpy as np
import pytest

from src.enumeration import Request
from src.enumeration_addresses import Surface
from src.revision_area import Menu
from src.revision_grade import benefit_stats, benefit_table, calibration, records, summary


def test_a_continuum():
    s = Surface.from_request(Request(("who",), ("Harry", "Sally", "Tony")))
    locations = s.convert([(0, 1), (1, 2), (2, 3)])
    a = Menu(("harry", "sally"), locations[:2], np.array([0.6, 0.38]), 0.1)
    b = Menu(("harry", "sally", "tony"), locations, np.array([0.6, 0.29, 0.88]), 0.1)
    y = [{"harry", "tony"}, {"sally", "harry"}]
    old = records([a, a], y, [s, s])
    new = records([b, b], y, [s, s])
    c = np.array([7, 3])
    z = summary(old["integrated"], new["integrated"], np.array([1.0, 0.0]), c, 2)
    assert z["passes"] == 4 and z["input_tokens"] == 24
    assert z["hits"] == pytest.approx(3.6)
    assert z["returned"] == pytest.approx(3.9)
    assert z["em_f1"] == pytest.approx(7.2 / 7.9)
    assert z["contained"] == 2
    agg = benefit_table([a, a], [b, b], y, [s, s])
    t = benefit_stats(agg, np.full(2, 0.5))
    assert t["paid"] == 1 and t["dropped"] == t["new"] == t["changed"] == 1.0
    v = summary(old["center"], new["center"], np.ones(2), c, 2, "center")
    assert v["fixed"] == v["lost"] == 1
    assert np.isclose(t["actual_gain"], np.mean(new["integrated"][:, 3] - old["integrated"][:, 3]))


def test_silence():
    s = Surface.from_request(Request(("where",), ("None",)))
    m = Menu((), (), np.array([]), 0.8)
    gold = [set(), {"none"}]
    a = records([m, m], gold, [s, s])
    assert np.array_equal(a["integrated"][:, :3], [[1, 1, 1], [0, 1, 1]])
    (c,) = calibration([m, m], gold)
    assert c["role"] == "empty" and c["truth"] == 0.5
    assert np.isclose(c["ece10"], 0.3)
    assert np.isclose(c["brier"], 0.34)
