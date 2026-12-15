import itertools
import random
from fractions import Fraction as F
from types import SimpleNamespace

import pytest

from src.menu_bound import (
    BASE,
    RIVAL,
    SCALE,
    Checked,
    Problem,
    amount,
    check,
    decode,
    encode,
    matrix,
    ratio,
    validate,
    verify,
)
from src.menu_search import solve, square


def optimal_one_constraint(table):
    """Enumerate all pure points and cuts of their chords, independent of groups or prices."""
    points = [
        tuple(map(sum, zip(*profile, strict=True))) for profile in itertools.product(*table.blocks)
    ]
    b = table.budget[0]
    options = [F(c) for c, v in points if v <= b]
    for (a, x), (c, y) in itertools.product(points, repeat=2):
        if x < b < y:
            options.append(a + F((c - a) * (b - x), y - x))
    return min(options)


@pytest.mark.parametrize("seed", range(140))
def test_enum(seed):
    r = random.Random(seed)
    q = Problem(
        [
            [(r.randrange(3, 10), 0)]
            + [(r.randrange(0, 12), r.randrange(-4, 8)) for _ in range(r.randrange(1, 4))]
            for _ in range(r.randrange(1, 5))
        ],
        (r.randrange(0, 4),),
    )
    truth = optimal_one_constraint(q)
    result, weights, prices = solve(q, unit=1)
    assert result.exact and result.low == truth
    assert check(q, weights, prices) == result


@pytest.mark.parametrize("seed", range(120))
def test_constructed_dual(seed):
    """Use known exact prices for an optimum with 1 to 4 arbitrary active constraints."""
    rng = random.Random(seed)
    k = rng.randrange(1, 5)
    prices = [F(rng.randrange(1, 10), 2) for i in range(k)]
    budget = tuple(rng.randrange(1, 9) for _ in range(k))
    rows = []
    for i in range(k):
        losses = tuple(10 * int(i == j) for j in range(k))
        skipped = 100 + int(10 * prices[i])
        rows.append([(skipped, *(0,) * k), (100, *losses), (104, *losses)])
    exact = sum(100 + (10 - b) * v for b, v in zip(budget, prices, strict=True))
    for scale in [1, SCALE]:
        scaled = Problem(
            [[tuple(scale * x for x in row) for row in g] for g in rows],
            tuple(x * scale for x in budget),
        )
        result, weights, proposal = solve(scaled, unit=scale)
        assert proposal == prices
        assert result.exact and result.low == exact * scale and result.active == k * 2
        for i, v in enumerate(weights):
            assert v[1] == F(budget[i], 10)


def test_reference_may_be_duplicate_or_chosen_at_an_endpoint():
    t = Problem([[(5, 0, 0), (2, 0, 1), (3, 2, 2), (5, 0, 0)]], (0, 0))
    c, _, _ = solve(t, unit=1)
    assert c.exact and c.low == 5
    with pytest.raises(ArithmeticError):
        solve(Problem([[(1, 2)]], (0,)), unit=1)


def sample():
    z = amount(0)
    fees = [amount(1), amount(2)]
    base = [amount(6), amount(5), amount(0.5), z, z, z, z]
    alt = [amount(2), amount(0.5), amount(0.25), amount(1), z, z, z]
    p = dict(setup=fees, denom=[100, 100, 10, 5], blocks=[[base, alt], [base, alt]])
    return SimpleNamespace(panel=p, methods=[BASE, RIVAL])


def test_grouping_and_meter():
    t = sample()
    validate(t.panel, t.methods)
    for scope, val in [("block", 9), ("collection", F(19, 2)), ("mix", F(19, 2))]:
        a = matrix([t.panel], scope, "protected")
        c, _, _ = solve(a)
        assert c.exact and c.low / SCALE == val
    a = matrix([t.panel], "block", "protected", 5000, False, False)
    assert a.blocks[1][0][0] / SCALE == 3
    assert a.blocks[1][1][0] / SCALE == 1.5
    s = matrix([t.panel, t.panel], "collection", "strict_all")
    assert s.budget == (0,) * 4
    a = matrix([t.panel, t.panel], "mix", "ordinary")
    assert a.blocks[0][0][0] / SCALE == 26
    assert a.budget == (2 * SCALE, 2 * SCALE)


@pytest.mark.parametrize("j", range(8))
def test_untrusted_receipt(j):
    t = sample()
    cfg = dict(scope="mix", criteria="protected")
    a = matrix([t.panel], **cfg)
    c, w, prices = solve(a)
    proof = dict(
        panel="test",
        settings=cfg,
        lo=encode(c.low),
        hi=encode(c.high),
        weights=[[[i, encode(x)] for i, x in row.items()] for row in w],
        prices=[encode(x) for x in prices],
    )
    top = dict(version=1, scale=SCALE, methods=t.methods, panels={"test": t.panel}, proofs=[proof])
    assert verify(top) == (1, 1)
    if j == 0:
        proof["lo"][0] += 1
    if j == 1:
        proof["weights"][0].append(proof["weights"][0][0])
    if j == 2:
        proof["prices"][0] = [0, 1]
    if j == 3:
        proof["prices"][1] = [-1, 1]
    if j == 4:
        proof["weights"][0][0][1] = [1, 2**128]
    if j == 5:
        t.panel["blocks"][1][0][-1] = 1
    if j == 6:
        top["proofs"].append(proof)
    if j == 7:
        top["scale"] += 1
    with pytest.raises(ValueError):
        verify(top)


@pytest.mark.parametrize("n", range(62))
def test_amount(n):
    value = (-1.0) ** n * 2 ** (-n)
    assert F(amount(value), SCALE) == F(value)
    q = F(n - 23, 5)
    assert ratio(encode(q)) == q


def test_invalid():
    assert square([[1, 1], [1, 1]], [1, 2]) is None
    assert square([[0, 1], [2, 1]], [3, 4]) == [F(1, 2), F(3)]
    with pytest.raises(ValueError):
        square([[1]], [1, 2])
    for args in [([], (0,)), ([[]], (1,)), ([[(1, 1)]], ()), ([[(2,)]], (2,)), ([[(-1, 1)]], (0,))]:
        with pytest.raises(ValueError):
            Problem(*args)
    for val in ([-1, 0], [1, False], [0.2, 1], (0, 1), [1, -1], [7]):
        with pytest.raises(ValueError):
            ratio(val)
    with pytest.raises(ValueError):
        amount(2.0 ** (-200))
    with pytest.raises(ValueError):
        decode([[True, [2, 3]]])
    assert Checked(F(0), F(0), (), 0).exact
