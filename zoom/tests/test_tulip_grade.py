import numpy as np

from src.azalea_scope import Guard
from src.tulip_grade import MENUS, groups, risk, select


def test_select_against_an_independent_direct_peak_and_break_identical_ties():
    x = np.zeros((len(MENUS), 3), dtype="u2")
    x[MENUS.index("margin_best__independent")] = [220, 235, 300]
    x[MENUS.index("pulse16_65_0__coupled")] = [225, 236, 300]
    x[MENUS.index("pulse8_65_0__coupled")] = [224, 236, 301]
    x[MENUS.index("pulse8_65_50__coupled")] = [224, 236, 301]
    x[MENUS.index("thinpulse_100_50__coupled")] = [200, 318, 400]
    x[MENUS.index("thinpulse_100_50__independent")] = [400, 450, 460]
    r = select(x)
    assert r["policy"] == "pulse8_65_0__coupled" and r["minimum"] == 1 and r["margin"] == 6
    m = groups((*MENUS, "sentences", "unprotected"))
    assert m["direct"].sum() == 155 and m["ordered"].sum() == 172
    assert r["raw"].endswith("__coupled") and r["slope"].endswith("__coupled")


def test_two_fragments_do_not_debit_a_hidden_word_twice():
    g = Guard.make("It is only a guess. Many are doubtful today.".split())
    p = np.r_[0, np.cumsum([0, 0, 1, 0, 0, 0, 0, 1, 0])]
    assert risk(g, p, ()) == (0, 0, 0, 0)
    assert risk(g, p, ((0, 1), (3, 4))) == (1, 1, 1, 1)
    assert risk(g, p, ((0, 2), (4, 7), (8, 9))) == (2, 2, 2, 1)
    assert risk(g, p, ((0, 6), (7, 9))) == (2, 1, 0, 0)
    assert risk(g, p, ((0, 9),)) == (2, 0, 0, 0)
