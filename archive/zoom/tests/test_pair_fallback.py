from fractions import Fraction

import numpy as np

from src.pair_fallback import events, knots, walk


def test_ties():
    assert list(events([4, 4, 0], [1, 2, 4])) == [(Fraction(0), 1), (Fraction(2), 2)]
    assert list(events([4, 4, 4], [4, 4, 4])) == []
    assert list(events([10, 8, 6, 4], [1, 3, 5, 7])) == [(Fraction(1), 3)]
    assert list(events([1], [2])) == []


def test_brute_all_boundaries():
    r = np.random.default_rng(8827)
    for _ in range(50):
        a, b = r.integers(-4, 6, size=(2, 4)).tolist()
        s = sorted(a, reverse=True)
        changes = list(events(s, b))
        knots0 = {
            Fraction(s[i] - s[j], b[j] - b[i])
            for i in range(4)
            for j in range(i + 1, 4)
            if b[j] > b[i]
        }
        for x in sorted(knots0 | {Fraction(0), Fraction(10**4)}):
            current = 0
            for z, k in changes:
                if x > z:
                    current = k
            assert current == max(range(4), key=lambda j: s[j] + x * b[j])


def test_simultaneous_events():
    s = np.array([[4, 4, 2, 1], [3, 2, 1, -1], [9, 9, 9, 9]], float)
    t = np.array([[0, 1, 3, -2], [3, 4, 5, -10], [3, 2, 5, 5]], float)
    d = knots(s, t, np.array([4, 3, 4]))
    assert list(d["knots"]) == ["0", "1"]
    assert d["at_one"].tolist() == [1, 0, 2]
    assert d["pure"].tolist() == [2, 2, 2]
    assert np.array_equal(d["events"], knots(s, t, np.array([4, 3, 4]), True)["events"])


def test_sequential_exit():
    width = np.array([1, 4, 4, 4])
    a = (np.zeros(4), np.array([0.0, 0.03, 0.01, 0.04]))
    b = (np.ones(4) * 3, np.array([0.0, 0.01, 0.0, 0.04]))
    stage, pick = walk(0.03, a, b, width)
    assert stage.tolist() == [0, 2, 1, 3]
    assert pick.tolist() == [0, 3, 0, 0]
