from dataclasses import replace
from fractions import Fraction
from itertools import product
from math import comb

import pytest

from src.sentry_coin import OPTIONS, Counter, bound, certify, ladder


def exhaustive(rates, den, allow):
    length = len(rates) + allow
    failures = 0
    for sequence in product(range(den), repeat=length):
        state = 0
        for coin in sequence:
            if coin < rates[state]:
                state += 1
                if state == len(rates):
                    break
        else:
            failures += 1
    return Fraction(failures, den**length)


@pytest.mark.parametrize("rate", [r for k in (1, 2, 3) for r in product((1, 2, 3), repeat=k)])
@pytest.mark.parametrize("m", [0, 1, 2, 4])
def test_sharp(rate, m):
    assert bound(rate, m, 3) == exhaustive(rate, 3, m)


@pytest.mark.parametrize("m", [0, 1, 4, 8, 15, 169])
@pytest.mark.parametrize("k", range(1, 10))
def test_constant_check(m, k):
    p = Fraction(17, 21)
    limit = sum(comb(k + m, i) * p**i * (1 - p) ** (k + m - i) for i in range(k))
    assert bound((17,) * k, m, 21) == limit


@pytest.mark.parametrize("j,b", OPTIONS)
@pytest.mark.parametrize("d", [2, 16, 2**20])
@pytest.mark.parametrize("m", [0, 2, 15, 170])
def test_minimality(j, b, d, m):
    v = certify(j, b, m, d)
    assert v.failure <= Fraction(1, 20)
    assert v.probs == tuple(sorted(v.probs))
    assert 0 < min(v.probs) <= max(v.probs) <= 1
    assert all(
        0
        <= Fraction(k, d) - Fraction(v.rates[0] * b**i, d - v.rates[0] + v.rates[0] * b**i)
        < Fraction(1, d)
        for i, k in enumerate(v.rates)
    )
    if v.rates[0] > 1:
        assert bound(ladder(v.rates[0] - 1, j, b, d), m, d) > Fraction(1, 20)
    with pytest.raises(ArithmeticError):
        replace(v, failure=Fraction(1)).verify()


def test_no_free_information():
    c = Counter(certify(1, 1, 1), 10)

    def no(*args):
        raise AssertionError

    assert c.reply(3, no, lambda d: d - 1) == 3 and c.audits == 0
    assert c.reply(None, lambda: 7, no) == 7
    assert c.reply(1, lambda: 1, lambda _: 0) == 1 and not c.done
    assert c.reply(1, lambda: 7, lambda _: 0) == 7 and c.done
    for _ in range(6):
        assert c.reply(1, lambda: 8, no) == 8
    assert (c.caught, c.audits, c.offered) == (1, 2, 3)
    with pytest.raises(ValueError):
        c.reply(None, no, no)


@pytest.mark.parametrize("rates", [(), (0,), (-1,), (1.2,), (4, 5), (True,)])
def test_bad(rates):
    with pytest.raises(ValueError):
        bound(rates, 2, 4)


def test_wrong_tail():
    with pytest.raises(ValueError):
        certify(1, 1, 1, 10, 0.05)
    with pytest.raises(ValueError):
        certify(1, 1, -1)
    with pytest.raises(ValueError):
        ladder(2, 3, 0)
    with pytest.raises(ValueError):
        Counter(certify(1, 1, 1), 1)
