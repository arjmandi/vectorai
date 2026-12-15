from itertools import product

import numpy as np
import pytest

from src.clause_bert import Work
from src.marker_buy import Windows
from src.marker_service import execute, located


class Book:
    ptr = np.array([0, 5])
    keys = ["A"]

    def __len__(self):
        return 1


def data():
    covers = [[0, 1, 2], [1, 2, 3], [2, 3, 4], [4]]
    return [
        Work([j, 2, 3, 4, 0], 1, 0, 0, [(i + 1, seg) for i, seg in enumerate(w)])
        for j, w in enumerate(covers)
    ]


def certificate(book, work):
    mask = located(book, work)
    n = len(work)
    return mask, Windows(n, mask["lower"].ravel(), mask["upper"].ravel())


@pytest.mark.parametrize("purchase", list(product([False, True], repeat=4)))
def test_live_markers(purchase):
    book = Book()
    windows = data()
    mask, reader = certificate(book, windows)
    seen = []

    def network(batch):
        values = np.zeros((len(batch), 512))
        for i, r in enumerate(batch):
            seen.append(r.ids[0])
            for ix, j in r.pack:
                values[i, ix] = (1 + r.ids[0] * 5 + j) / 25
        return np.full((len(batch), 3), 1 / 3), values

    order = np.array(purchase)
    reveal = reader.ready(order)
    scores, n, tokens = execute(book, windows, mask, order, reveal, network)
    assert seen == np.flatnonzero(order).tolist()
    assert n == sum(purchase) and tokens == 5 * n
    for j, value in zip(np.flatnonzero(reveal), scores, strict=True):
        expected = np.mean(
            [(1 + i * 5 + j) / 25 for i, r in enumerate(windows) if j in {s for _, s in r.pack}]
        )
        assert value == pytest.approx(expected)
    with pytest.raises(ArithmeticError):
        execute(book, windows, mask, order, ~reveal, network)


def test_disjoint_forecast_is_forbidden():
    rows = data()
    rows[-1].pack.append((2, 0))
    with pytest.raises(ArithmeticError):
        located(Book(), rows)


def test_unowned_marker_is_forbidden():
    rows = data()
    rows[-1].pack.append((2, 5))
    with pytest.raises(ArithmeticError):
        located(Book(), rows)
