from fractions import Fraction as Q

import numpy as np
import pytest

from src.olive import cap_factor, decisions, extreme, gain, length_factor, thresholds, witness


@pytest.mark.parametrize("k", range(1, 31))
def test_uniform(k):
    peak = cap_factor(k)
    a = max(1, k - 1)
    assert length_factor(a, k) == peak == max(length_factor(i, k) for i in range(1, k + 1))
    w = (peak.denominator,) + (0,) * (k - 1)
    assert decisions(a, peak.numerator, w)[0] == (-1, 0, 0, 0)
    assert decisions(a, peak.numerator + 1, w)[0][-1] == 1
    assert decisions(a, peak.numerator - 1, w)[0][-1] == -1


@pytest.mark.parametrize("k", range(1, 15))
def test_all(k):
    for a in range(1, k + 1):
        for r in range(1, k + 1):
            bound = max(gain(a, r, h) for h in range(k - a + 1))
            for h in range(k - a + 1):
                assert gain(a, r, h) == witness(a, r, h)
            compare = max(
                extreme(a, b, c, r)
                for b in range(1, k + 1)
                for c in range(min(b, a) + 1)
                if 2 * c < a + b
            )
            assert bound == compare
            w = tuple(int(i + 1 == r) for i in range(k))
            assert thresholds(a, w)[0][-1] == compare


@pytest.mark.parametrize("seed", range(25))
def test_uneven(seed):
    rng = np.random.default_rng(seed)
    k = int(rng.integers(1, 16))
    a = int(rng.integers(1, k + 1))
    w = tuple(map(int, rng.integers(1, 10**9, size=k)))
    peaks, h = thresholds(a, w)
    assert peaks[-1] == sum(v * witness(a, i + 1, h) for i, v in enumerate(w))
    lim = max(
        sum(v * extreme(a, b, c, i + 1) for i, v in enumerate(w))
        for b in range(1, k + 1)
        for c in range(min(a, b) + 1)
        if 2 * c < a + b
    )
    assert peaks[-1] == lim
    assert tuple(sorted(peaks, reverse=True)) == peaks


def test_small_and_long():
    assert cap_factor(30) == Q(118, 31)
    assert length_factor(1, 2) == 2
    assert length_factor(30, 30) == Q(60, 31)
    assert thresholds(1, [0, 0])[0][-1] == 0
    assert decisions(1, 1, [0])[0] == (1,) * 4
    with pytest.raises(ValueError):
        decisions(1, -1, [0])
    with pytest.raises(ValueError):
        thresholds(2, [1])
    with pytest.raises(ValueError):
        thresholds(1, [-1])
