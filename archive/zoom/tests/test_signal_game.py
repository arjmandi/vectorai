from fractions import Fraction
from itertools import combinations_with_replacement, product
from random import Random

import pytest

from src.channel import SCALE, Entry
from src.signal_game import (
    ALPHABET,
    Channel,
    Code,
    contributions,
    dot,
    evaluate,
    groups,
    integers,
    lowest_sums,
    main_decoders,
    oracle,
    pack,
    unpack,
)
from src.signal_search import fit, impossible, static


def simple():
    cases = [
        Entry(500, 1, 1, 1, 1, ((0, 0),) * 4),
        Entry(500, 2, 2, 1, 1, ((SCALE, SCALE),) + ((0, 0),) * 3),
    ]
    return cases, [1000] * 4


@pytest.mark.parametrize("seed", range(56))
def test_pricing(seed):
    r = Random(seed)
    n = r.randrange(1, 6)
    rows = [tuple(r.randrange(-12, 13) for _ in ALPHABET) for _ in range(n)]
    ans = lowest_sums(rows)
    for mask in range(1, 32):
        assert ans[mask] == sum(
            min(v for i, v in enumerate(row) if mask & (1 << i)) for row in rows
        )
    cases = [
        Entry(
            r.randint(1, 10),
            1,
            0,
            1,
            r.randrange(2),
            tuple((r.randint(-10, 10) * SCALE // 10, r.randint(-1, 1) * SCALE) for _ in range(4)),
        )
        for _ in range(2)
    ]
    (g,) = groups(cases, "none")
    k = 1 + seed % 5
    e = r.randint(0, 1000 * (k - 1) // k)
    ch = Channel(k, e)
    prices = integers([Fraction(r.randint(0, 8), r.randint(1, 9)) for _ in range(4)])
    best, code = oracle(g, ch, prices)
    direct = []
    for labels in combinations_with_replacement(ALPHABET, k):
        local = []
        for send in product(sorted(set(labels)), repeat=len(g.rows)):
            c = Code(labels, send)
            local.append(dot(contributions(g, ch, c), prices))
        assert oracle(g, ch, prices, labels)[0] == min(local)
        direct.extend(local)
    assert best == min(direct)
    assert code == Code.parse(code.pack())


@pytest.mark.parametrize(
    "k,e", [(1, 0), (2, 0), (2, 10), (2, 100), (2, 500), (3, 150), (4, 500), (5, 800)]
)
def test_binary(k, e):
    cases, d = simple()
    g = groups(cases, "none")
    ch = Channel(k, e)
    res, info, (low, high) = fit(g, ch, d)
    assert low == high and info["exact"]
    if k == 1 or e * k == 1000 * (k - 1):
        assert high == Fraction(98, 100)
    elif not e:
        assert high == Fraction(49, 100)
    elif k == 2 and e <= 20:
        assert high == Fraction(49, 100) + Fraction(49, 100) * e / (1000 - e)
    elif k == 2:
        assert high == 1 - Fraction(10, e)
    state = pack("none", ch, res.laws, res.prices)
    cc, law, price = unpack(state)
    assert evaluate(g, cc, d, law, price) == (info, (low, high))
    trial, no = static(g, ch, d, res)
    fixed = main_decoders(law)
    if no:
        assert impossible(g, ch, d, fixed, trial.prices) > 0
    else:
        chk, interval = evaluate(g, ch, d, trial.laws, trial.prices, fixed)
        assert interval[0] == interval[1] >= low and chk["exact"]


def test_bad():
    for k, e in [(0, 0), (1, 1), (3, 667), (4, 751), (4, -1), (6, 0)]:
        with pytest.raises(ValueError):
            Channel(k, e)
    g = groups(simple()[0], "none")[0]
    for code in (
        Code((3, 4), (1, 1)),
        Code((1,), (1, 1)),
        Code((2, 0), (0, 0)),
        Code((1, 1), (1,)),
    ):
        with pytest.raises(ValueError):
            contributions(g, Channel(2, 0), code)
    with pytest.raises(ValueError):
        Code.parse(["42", "1b3"])


def test_separation():
    cases, d = simple()
    ch = Channel(2, 100)
    g = groups(cases, "none")
    p = [Fraction(0), Fraction(1), Fraction(0), Fraction(0)]
    assert impossible(g, ch, d, [(0, 1)], p) == Fraction(4, 100)
    assert impossible(g, ch, d, [(1, 1)], p) < 0
