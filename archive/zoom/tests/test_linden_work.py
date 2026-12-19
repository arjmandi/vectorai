import numpy as np

from src.linden_work import affordable, price, rights


def test_width_is_not_a_measure_of_arithmetic():
    y = np.array([[4, 9], [5, 7], [6, 6], [9, 9]])
    assert affordable(y, [5, 7], "active").tolist() == [True, True, False, False]
    assert affordable(y, [5, 7], "padded").tolist() == [False, True, True, False]
    assert affordable(y, [5, 7], "both").tolist() == [False, True, False, False]
    assert rights(("aspen", "oracle6")) == "extra"
    assert rights(("aspen", "book12")) == "book"
    assert rights(("aspen", "masked")) == "common"
    row = dict(mac=123, padded_mac=144, charged_mac=135, padded_charged_mac=155)
    assert price(("linden",), row, None) == (135, 155)
    assert price(("poplar",), row, None) == (123, 144)
