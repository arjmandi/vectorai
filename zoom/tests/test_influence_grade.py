from dataclasses import asdict

import numpy as np
import pytest

from src.influence_grade import PLAIN, Plan, cases, choose, diagnostics, grade, menu


def test_choice():
    tests = menu()
    assert len(set(tests)) == 420
    tab = [
        dict(**asdict(t), reward=1.0 if t.depth == 64 else (0.992 if t.depth == 48 else 0.0))
        for t in tests
    ]
    winners = choose(tab)
    assert len(winners) == 25
    assert {v["depth"] for v in winners if v["peak"]} == {64}
    assert {v["depth"] for v in winners if v["efficient"]} == {48}
    assert sum(v["peak"] for v in winners) == 5
    assert all(v["price"] == v["gain"] == 0.5 for v in winners)
    assert {v["version"] for v in winners if v["method"] == "paid"} == {"blend"}
    assert choose(tab[::-1]) == winners
    with pytest.raises(ValueError):
        choose(tab[1:])
    assert len(set(cases())) == 20


@pytest.mark.parametrize("index,value", [(0, "bad"), (1, 63), (2, "blend"), (3, 0.8), (4, 0.55)])
def test_bad(index, value):
    args = ["field", 64, "tree", 0.75, 1.0]
    p = Plan(*args)
    assert Plan.read(asdict(p)) == p
    args[index] = value
    with pytest.raises(ValueError):
        Plan(*args)


def test_plain():
    s = np.array([[-8.0, 1.0, -2.0]])
    np.testing.assert_array_equal(s, PLAIN.scores(s, s))
    with pytest.raises(ValueError):
        Plan("plain", 0, "none", 0.0, 0.75)


def test_levels():
    mask = np.array([[[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 1, 1]]], bool)
    cost = np.array([[200, 120, 178]])
    support = np.array([[1, 2, 2]], "u1")
    n = np.array([2])
    stats = grade(mask, cost, support, n, "nested")
    np.testing.assert_array_equal(stats["complete"], [[0, 1, 1, 1]])
    np.testing.assert_array_equal(stats["fraction"], [[0.5, 1, 1, 1]])
    with pytest.raises(ArithmeticError):
        grade(mask, cost * 2, support, n, "nested")
    mask[0, -1, 1] = False
    with pytest.raises(ArithmeticError):
        grade(mask, cost, support, n, "nested")


def test_diagnostics():
    d = diagnostics(
        np.zeros((1, 5)), np.array([[2, 1, 0, 0, 0]]), np.array([[1, 0, 1, 0, 0]], bool)
    )
    assert d["actual"][0] == 2 and d["unseen"][0] == 1
    assert d["unseen_loss"][0] == pytest.approx(3 * np.log(2.0))
    assert d["brier"][0] == 1.25
