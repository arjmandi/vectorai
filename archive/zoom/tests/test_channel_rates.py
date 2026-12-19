from decimal import Decimal, localcontext
from fractions import Fraction
from math import log2
from random import Random

import numpy as np
import pytest

from experiments.channel_rates import pack
from src.channel import COST, SCALE, Entry
from src.channel_fit import propose, sample
from src.channel_math import UNIT, core, decay, natural, rounded
from src.channel_rates import (
    CENTI,
    GRID,
    MIX,
    PRICE,
    Q,
    assess,
    certify,
    check_grid,
    feasible,
    info_upper,
    lower_bound,
    prepare,
    quantize,
)


@pytest.mark.parametrize("seed", range(80))
def test_intervals(seed):
    r = Random(seed)
    n = r.randrange(1, 1 << r.randint(1, 2000))
    d = r.randrange(1, 1 << r.randint(1, 2000))
    with localcontext() as ctx:
        ctx.prec = 120
        x = Decimal(n) / d
        lo, hi = natural(n, d)
        assert lo <= x.ln() * UNIT <= hi
        assert (hi - lo) * 10**24 < UNIT
        lo, hi = decay(n, d)
        assert 0 <= lo <= hi <= UNIT and (hi - lo) * 10**20 < UNIT
        if x < 2000:
            assert lo <= (-x).exp() * UNIT <= hi
        else:
            assert lo == 0 and hi >= 1


@pytest.mark.parametrize("p", [-173, -1, 0, 1, 2, 10, 40, 170])
def test_extremes(p):
    for k in (-1, 0, 1):
        a, b = ((1 << max(0, p)) << 190) + k, (1 << max(0, -p)) << 190
        lo, hi = natural(a, b)
        with localcontext() as ctx:
            ctx.prec = 120
            assert lo <= (Decimal(a) / b).ln() * UNIT <= hi
    assert natural(1, 1) == (0, 0)
    assert decay(0, 1) == (UNIT, UNIT)
    for func in (natural, decay):
        for pair in [(1.0, 1), (-1, 1), (1, 0), (1, -1)]:
            with pytest.raises(ValueError):
                func(*pair)
    with pytest.raises(ValueError):
        core(3, 1)
    assert rounded(135, 4) == "0.0135" and rounded(-25, 1) == "-2.5"


def binary(view):
    x = Entry(500, 1, 1, 1, 1, ((0, 0),) * 4)
    y = Entry(500, 2, 2, 1, 1, ((SCALE, SCALE),) + ((0, 0),) * 3)
    cases = [x, y]
    strict = {x.rows(): [Q, 0, 0, 0, 0], y.rows(): [0, Q, 0, 0, 0]}
    denom = [1000] * 4
    return prepare(cases, denom, strict, view), sample(cases, view, denom)


def binary_entropy(p):
    return -p * log2(p) - (1 - p) * log2(1 - p)


@pytest.mark.parametrize("c", [75, 90])
def test_known_solution(c):
    game, data = binary("none")
    b = c / 100
    sol = propose(data, b)
    row, (low, high) = certify(game, pack("none", c, sol))
    # Half of the requests need the paid read with probability >= .98.
    # Given that rate, make the two rows as close as possible.
    expected = binary_entropy(b) - (binary_entropy(0.98) + binary_entropy(2 * b - 0.98)) / 2
    assert low / GRID <= expected <= high / GRID
    assert high - low < GRID // 1000000
    assert row["certified"] and row["reads"] <= b and row["f1"] >= -0.01
    assert min(row[k] for k in ("late", "hard", "source")) >= -0.01


def test_free_signal():
    game, data = binary("rank")
    law = pack("rank", 75, propose(data, 0.75))
    report, (a, b) = certify(game, law)
    assert a == 0 and b <= 1 and report["certified"]
    assert info_upper(game.rows, game.safe, Q) == 0
    for changes in (dict(priors=law["priors"][:-1]), dict(price=[-1] * 5), dict(centi=110)):
        with pytest.raises(ValueError):
            certify(game, dict(law, **changes))


def test_repair():
    game, _ = binary("none")
    bad = [[Q, 0, 0, 0, 0]] * 2
    p, score, mix, alpha, error = feasible(game, 75, bad)
    assert alpha == MIX * 98 // 100 and error == Fraction(49, 100)
    assert score[3] == game.limits(75)[3] * Q * MIX
    assert sum(mix) == Q * MIX * 1000
    assert assess(game.rows, p, Q * MIX) == (score, mix)
    with pytest.raises(ValueError):
        assess(game.rows, p, Q)
    with pytest.raises(ValueError):
        feasible(game, 50, bad)
    with pytest.raises(ValueError):
        quantize([0] * 5)


@pytest.mark.parametrize("seed", range(30))
def test_any_prices(seed):
    rng = np.random.default_rng(seed)
    game, _ = binary("none")
    prior = quantize(list(map(int, rng.integers(1, 100, size=5))))
    if seed % 3 == 0:
        prior = [Q, 0, 0, 0, 0]
    prices = [int(t * PRICE) for t in rng.random(5) * 6]
    for b in (75, 90):
        weak, penalty, _ = lower_bound(game, b, prices, [prior])
        ideal = binary_entropy(b / 100) - (binary_entropy(0.98) + binary_entropy(b / 50 - 0.98)) / 2
        assert penalty >= 0 and weak <= ideal * 1000 * UNIT * np.log(2)
        _, (a, h) = certify(game, dict(price=prices, priors=[prior], view="none", centi=b))
        assert a / GRID <= ideal <= h / GRID
        assert len(prior) == len(COST)


def test_checks():
    view = ("none", "rank", "span")
    grid = {(s, c): (200 - c, 202 - c) if c < 200 else (0, 0) for c in CENTI for s in view}
    check_grid(grid)
    grid["none", 75] = (180, 180)
    with pytest.raises(ValueError):
        check_grid(grid)
    with pytest.raises(ValueError):
        check_grid({})
    with pytest.raises(ValueError):
        propose(binary("none")[1], 0)
