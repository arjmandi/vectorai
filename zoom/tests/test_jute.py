from fractions import Fraction

import numpy as np
import pytest

from src.jute import FAR, NEG, POLICIES, UNIT, K, Sweep, encode, select


def top(score, keys, kind, t):
    v = [
        (Fraction(int(z), 1 << 25) + t * (j if kind == "pair" else int(j > 0)), -int(keys[j]), j)
        for j, z in enumerate(score)
        if z != NEG
    ]
    return max(v)[2] if v else -1


@pytest.mark.parametrize("kind", POLICIES)
def test_exact(kind):
    rng = np.random.default_rng(8149)
    y = rng.integers(-20, 21, size=(31, K))
    y[rng.random(size=y.shape) < 0.32] = NEG
    y[0] = NEG
    y[1] = 0
    key = np.stack([rng.permutation(K) for _ in y])
    d = Sweep.make(y, key, kind)
    t = d.candidates()
    values = rng.integers(-10, 11, size=(*y.shape, 4))
    totals = d.totals(t, values)
    for k, j in enumerate(t):
        choice = np.array(
            [top(a, b, kind, Fraction(int(j), UNIT)) for a, b in zip(y, key, strict=True)]
        )
        assert np.array_equal(choice, d.choice(int(j)))
        assert np.array_equal(
            totals[k], values[np.where(choice >= 0)[0], choice[choice >= 0]].sum(0)
        )
    seen = np.zeros_like(d.ok)
    for v in range(-120 * 40 - 1, 120 * 40 + 2):
        hit = d.active(v)
        seen |= hit
    assert np.array_equal(seen, d.ok)


def test_tie_only():
    scores = encode(np.array([[0, 1, 2, -np.inf, -np.inf, -np.inf]]))
    d = Sweep.make(scores, np.array([[7, 1, 2, 3, 4, 5]], "i1"), "pair")
    assert tuple(d.choice(t)[0] for t in (-UNIT - 1, -UNIT, -UNIT + 1)) == (0, 1, 2)
    assert d.hi[0, 1] == d.lo[0, 1] == -UNIT
    assert set(d.candidates()) >= {-UNIT, 0}
    assert d.totals(d.candidates(), np.ones((1, 6, 2), int)).min() == 1
    with pytest.raises(ValueError):
        d.active(FAR)
    with pytest.raises(ValueError):
        encode(np.array([1.0 / 3]))
    with pytest.raises(ValueError):
        encode(np.array([np.nan]))


def test_preference():
    t = np.array([-5, -1, 0, 1, 12])
    y = np.zeros((5, 4), int)
    assert select(y, t) == 2
    y[0, 0] = y[1, 0] = y[3, 0] = 1
    assert select(y, t) == 1
    y[1, -1] = 2
    assert select(y, t) == 3
    y[0, -2] = 1
    assert select(y, t) == 0
