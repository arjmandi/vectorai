import numpy as np

from src.apricot import BUDGET, CAT, MAIN, NAMESP, SIZE, TOTAL, route
from src.apricot_grade import PRIMARY, choose, controls, old


def test_identical_policy_before_and_after_changing_priorities():
    assert CAT[PRIMARY] == MAIN
    c = controls()
    assert len(set(c.values())) == len(c)
    for k in range(TOTAL):
        assert old(k) >= len(CAT)
        assert route(old(k)) == route(k)
        assert all((old(k), b) in c.values() for b in BUDGET)


def test_tolerance_is_stricter_than_f1_alone():
    lim = np.array([[30, 7, 5], [70, 13, 5]])
    q = np.zeros((TOTAL, 4))
    q[27] = [0.99, 0.99, 0.99, 0.76]
    q[58] = [0.90, 0.80, 0.80, 0.795]
    q[72] = [0.84, 0.85, 0.85, 0.8]
    q[77] = q[72]
    scores = q * np.array([100, 100, 20, 10])
    chosen = choose(lim, scores, np.full(4, 0.80))
    assert chosen["strict_overall_52"] == (72, 52)
    assert chosen["tolerant_overall_47"] == (58, 47)
    for k, name in enumerate(NAMESP):
        assert route(chosen["tolerant_" + name + "_" + str(SIZE)][0])[0] == k
