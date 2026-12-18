import numpy as np

from src.acacia_decision import names
from src.banyan import COLUMNS
from src.banyan_pair import compare, describe


def test_relocated_and_impossible_always_in_denominator():
    books = np.arange(3)
    y = np.zeros((3, 30, 3, len(COLUMNS)), "i")
    y[:, :12, :, :2] = 1
    y[:, 12:, :, 2] = 1
    y[:, 12, 2, 2] = 0
    y[:, 12, 2, [0, 3, 7, 9, 10]] = 1
    g = dict(books=books, possible=np.zeros((3, 30, 20, 3), bool))
    rows = describe(y, g)
    assert rows[-1]["hit"] == 39 and rows[-1]["moved"] == 3 and rows[-1]["n"] == 90
    d = dict(books=books, methods=np.array(names(11)), hit=np.zeros((3, 30, 93, 3), bool))
    d["hit"][:, :13, 0, :] = True
    a = compare(y, g, d)
    assert a[2]["mine"] == 39 and a[2]["rival"] == 36 and a[2]["positive"] == 10000
    assert a[-1]["n"] == 270 and a[-1]["methods"] == 43 and a[-1]["rival"] == 117
