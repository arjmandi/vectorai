from fractions import Fraction

import numpy as np

from src.calendula import Margins, select


def exact(z, offset):
    out = []
    for row in z:
        a, b, c = map(lambda x: Fraction(float(x)), row)
        out.append(2 if c + offset > max(a, b) else int(b > a))
    return out


def test_sweep_matches_every_partition_and_group():
    rng = np.random.default_rng(8822)
    for _trial in range(24):
        z = rng.integers(-3, 4, (7, 4, 3)) * 0.25
        y = rng.integers(-1, 3, len(z))
        g = np.array([[0, 1, 1], [3, 4, 2], [5, 6, 6]])
        m = Margins.make(z)
        b = m.intervals(y).gather(g)
        all_scores = b.tally()
        keep = b.tally(b.correct(m.zero))
        for j in range(m.size):
            off = m.choose(j)
            assert m.cut(off) == j
            v = np.array(exact(z[:, 1:].reshape(-1, 3), off)).reshape(len(y), 3)
            assert np.array_equal(v, m.predictions(j))
            good = (v == y[:, None])[g].all(1)
            assert np.array_equal(good, b.correct(j))
            assert np.array_equal(good.sum(0), all_scores[j])
            assert np.array_equal((good & b.correct(m.zero)).sum(0), keep[j])
            assert b.through().tally()[j, 0] == good.all(1).sum()
        a = select(m, y, g, [(1, 12), (1, 8)])
        assert a[3]["safe"] and a[1]["total"] >= a[0]["total"]


def test_incompatible_questions_and_three_widths():
    z = np.zeros((2, 4, 3))
    z[0, 1:, 0] = [0, 2, 2]
    z[1, 1:, 0] = [1, 3, 3]
    m = Margins.make(z)
    b = m.intervals(np.array([2, 0])).gather(np.array([[0, 1]]))
    assert b.tally().max(0).tolist() == [1, 1, 1]
    assert b.through().tally().max() == 0
    assert (m.predictions(m.zero) == 0).all()
    z[0, 1, 2] = 2.0**-85
    z[0, 1, 0] = 1.0
    m = Margins.make(z)
    assert m.cut(Fraction(1)) == 1
    assert m.cut(Fraction(1) - Fraction(1, 2**85)) == 0
