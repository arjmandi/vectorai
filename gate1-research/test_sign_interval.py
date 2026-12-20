import itertools
from fractions import Fraction

import numpy as np
import pytest
from sign_interval import TOTAL, Interval


@pytest.mark.parametrize("bits", range(6))
def test_grid_exhaustive(bits):
    for seq in itertools.product((0, 1), repeat=5):
        widths = (1, TOTAL - 1, TOTAL // 2, 30000, 7400)
        code = Interval(bits)
        lo = Fraction(0)
        hi = Fraction(1)
        for j, (prob, bit) in enumerate(zip(widths, seq, strict=True)):
            cut = lo + (hi - lo) * Fraction(TOTAL - prob, TOTAL)
            if bit:
                lo = cut
            else:
                hi = cut
            code.observe(prob, bit)
            hits = [t for t in range(1 << bits) if lo <= Fraction(t, 1 << bits) < hi]
            assert code.exists() == bool(hits)
            if hits:
                assert code.first() == hits[0]
                for index in hits:
                    dec = Interval(bits)
                    assert tuple(dec.read(p, index) for p in widths[: j + 1]) == seq[: j + 1]
                    assert dec.canonical(index) == (index == hits[0])


def test_prefix():
    rng = np.random.default_rng(591)
    w = Interval(1200)
    probs = rng.integers(1, TOTAL, size=2200)
    truth = (rng.random(len(probs)) < probs / TOTAL).astype(int)
    ok = 0
    for j, (p, x) in enumerate(zip(probs, truth, strict=True), 1):
        w.observe(p, int(x))
        if w.exists():
            assert ok == j - 1
            ok = j
            last = w.first()
    assert 500 < ok < len(truth)
    d = Interval(1200)
    np.testing.assert_array_equal([d.read(p, last) for p in probs[:ok]], truth[:ok])
    assert d.canonical(last)


def test_uniform():
    w = Interval(8)
    for j in [1, 0, 1, 1, 0, 0, 0, 0]:
        w.observe(TOTAL // 2, j)
    assert w.first() == 176 and w.spare_bits() == 0
    for n in (0, TOTAL):
        with pytest.raises(ValueError):
            w.observe(n, 1)
    with pytest.raises(ValueError):
        w.read(3, 256)
