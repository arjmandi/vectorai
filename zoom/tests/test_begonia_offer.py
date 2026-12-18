from fractions import Fraction

import numpy as np

from src.begonia_offer import MODES, compare, issue, policies, requests, thresholds
from src.calendula import Margins


def test_strict_override_and_offer_specificity():
    b = np.tile([[[1, 2, 3], [2, 1, 3], [2, 1, 3], [1, 2, 3]]], (3, 1, 1))
    s = np.tile([[[1.0, 0.0], [0.2, 0.3], [0.2, 0.3], [-0.2, 0.3]]], (3, 1, 1))
    z = compare(s, b)
    m = Margins.make(z)
    q = Margins.make(np.repeat(z[:, :1], 4, axis=1))
    assert issue(m, q, Fraction.from_float(0.2))[0].tolist() == [1, 0, 0, 2]
    assert issue(m, q, Fraction(0))[0].tolist() == [1, 2, 2, 2]
    assert np.array_equal(compare(b, None).argmax(-1), b.argmax(-1))


def test_sweep_matches_enumeration():
    rng = np.random.default_rng(413)
    y = np.array([-1, 1, 2, 0, 2, 1, 1, 0, 0, 2, 0, 1])
    g = np.arange(12).reshape(4, 3)
    z = compare(rng.integers(-2, 3, size=(12, 4, 2)), rng.normal(size=(12, 4, 3)))
    m = Margins.make(z)
    leader = np.array([1, 0, 1])
    for row, need in zip(thresholds(m, y, g, leader), (-1, 0, 10, 25), strict=True):
        candidates = []
        for i in range(m.size):
            p = m.predictions(i)
            correct = p == y[:, None]
            count = correct[g].all(1).sum(0)
            if (
                i == m.zero
                if need < 0
                else 100 * (p[y == 2] == 2).sum() >= need * (y == 2).sum() * 3
            ):
                candidates.append(
                    ((count - leader).min(), count.sum(), correct.sum(), -(p == 2).sum(), -i)
                )
        assert -row["rank"] == max(candidates)[-1]
        assert m.cut(-Fraction(row["threshold"])) == row["rank"]
    assert len({k.name for k in policies()}) == 4 * len(requests()) == 720
    assert len(MODES) == 4
