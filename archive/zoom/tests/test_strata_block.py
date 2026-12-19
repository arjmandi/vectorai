from fractions import Fraction as F

import numpy as np
import pytest

from src.native import extension
from src.strand import unseen
from src.strata import P, Plan, pair, read_window
from src.strata_block import B, floor_power, read_blocked, table


@pytest.mark.parametrize("mode", [2, 3])
@pytest.mark.parametrize("length", [1, 2, 254, 255, 256, 257, 511, 512, 513, 1281])
def test_both_recursions(mode, length):
    n = 2 * length + 10
    j = length + 2
    table0, _, _ = table(mode)
    rows = extension("strata_block").window(n, j, 3, j + length, table0, True, True, False, 0, 0)
    weights = [floor_power(mode, k) for k in range(B + 1)]
    assert rows[-1] == 2 * length
    for side, raw in enumerate(rows[:2]):
        ids = j - np.arange(length) if side == 0 else j + 1 + np.arange(length)
        u = extension("stride").sample(n, mode, ids)[:, 2]
        signal = [int((x + 1) * 32768) for x in u]
        x = y = 0
        coef = P
        for start in reversed(range(0, length, B)):
            z = signal[start : start + B]
            direct = sum((w >> 33) * a for w, a in zip(weights, z, strict=False))
            reverse = sum((w >> 33) * a for w, a in zip(weights, z[::-1], strict=False))
            x = (direct << 18) + x * weights[B] // P
            y += (reverse << 18) * coef // P
            coef = coef * weights[len(z)] // P
        assert pair(raw[:2]) == x and pair(raw[2:]) == y


@pytest.mark.parametrize("mode", [2, 3])
@pytest.mark.parametrize(
    "n,j,back,after",
    [
        (1, 0, 0, 0),
        (3, 0, 0, 2),
        (4, 1, 1, 2),
        (7, 6, 6, 0),
        (1843, 920, 920, 922),
        (2**50 + 1, 2**49, 0, 0),
        (2**50 + 1, 2**49, 1090, 1091),
        (2**50 + 1, 2**49, 1091, 1090),
        (2**50 + 1, 2**49, 1024, 1024),
        (2**50 + 1, 2**49, 4000, 680),
    ],
)
def test_against_single_terms(mode, n, j, back, after):
    a = j - back
    b = j + after
    p = Plan(n, mode, j, F(1), a, b, 0, 0, unseen(n, mode, j, a, b)[1], F(1))
    first, last = read_window(p)
    for both in (True, False):
        lo, hi, count, folded = read_blocked(p, both=both)
        assert count == p.count
        assert folded == (both and abs(back - after) <= 1 and n > 10**10)
        assert lo <= last and hi >= first
        assert abs(lo - first) < F(1, 10**11)
        assert abs(hi - last) < F(1, 10**11)


def test_invalid_table():
    w, _, _ = table(2)
    assert not w.flags.writeable
    ext = extension("strata_block")
    with pytest.raises(ValueError):
        ext.window(11, 5, 0, 10, np.zeros_like(w), False, False, False, 0, 0)
    with pytest.raises(ValueError):
        ext.window(11, 5, 0, 10, w, True, True, True, 0, 0)
