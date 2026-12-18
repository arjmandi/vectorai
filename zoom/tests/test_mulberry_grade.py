import numpy as np

from src.caraway_scope import CUT, END, ORIGINAL
from src.mulberry import Page
from src.mulberry_grade import KEYS, address, exact


def test_address_requires_round_trip_preserves_adjacent():
    ids = np.array([0, 2, 2, 4, 5, 7])
    assert address(ids, ((2, 3), (4, 5))) == ((1, 3), (3, 4))
    assert not address(ids, ((1, 3),))
    assert not address(ids, ((2, 4),))
    assert not address(ids, ((2, 5), (4, 6)))
    assert not address(ids, ((2, 3), (3, 4)))
    flags = np.array([END, CUT, END, 0, END, END])
    page = Page(ids, np.ones(6, int), ((0, 3), (1, 5), (3, 6)))
    y = exact(page, flags, [((2, 3), (4, 5))])
    assert (y[KEYS.index("set_30_2")] == 1).all()
    assert not y[KEYS.index("set_30_1")].any()
    assert not exact(page, flags, [((2, 3), (7, 8))]).any()
    assert not exact(page, flags, [((2, 4),)]).any()


def test_never_mix_annotations_and_price_after_protecting():
    n = 192
    flags = np.zeros(n, int)
    flags[[51, 99, -1]] = END
    flags[[1, 101]] = ORIGINAL
    page = Page(np.arange(n), np.ones(n, int), ((0, 100), (102, n)))
    y = exact(page, flags, [((2, 3),), ((168, 172),)])
    assert np.all(y == [0, 1, 1, 1])
    y = exact(page, flags, [((53, 86),), ((168, 172),)])
    assert np.all(y[:4] == [0, 1, 1, 1]) and y[4:].all()
    y = exact(page, flags, [((53, 55), (168, 172)), ((20, 23), (113, 120))])
    assert not y.any()
