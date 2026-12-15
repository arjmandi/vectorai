from fractions import Fraction
from itertools import product
from random import Random

import pytest

from src.invoice import BILLS, Experiment, cheapest, inspect, pack, parse, profile, proof, shuffle
from src.invoice_exact import columns, enter, improve, prices, rational, start
from src.menu_bound import SCALE, Problem, check

Z = (0, 0, 0.0, 0, 0)
A = (111, 1, 0.8, 1, 2)
B = (73, 1, 0.75, 1, 1)


def record(values=(A, B, Z)):
    return ((1, 0, 2), 1, 1, tuple(values))


@pytest.mark.parametrize("seed", range(56))
def test_pruning_preserves_cost(seed):
    rng = Random(seed)
    q = [(rng.randint(0, 20), *(rng.randint(-2, 4) for _ in range(3))) for _ in range(35)]
    q += [(20, 0, 0, 0), *q[:5]]
    slim = pack(q)
    assert max(slim[0][1:]) <= 0
    assert len(slim) <= len(set(q))
    for p in product([0, 3, 5], repeat=3):

        def price(row, p=p):
            return sum(x * y for x, y in zip(row, (1, *p), strict=True))

        assert min(map(price, q)) == min(map(price, slim))


@pytest.mark.parametrize("seed", range(45))
def test_fractional_task_and_identity(seed):
    rng = Random(seed)
    n = 2 + seed % 9
    rec = []
    for _ in range(n):
        positions = rng.sample(range(8), 3)
        v = float(rng.choice((0.2, 1, 0, 0.9, 0.607)))
        f = rng.randint(0, 1)
        rec.append(
            (
                positions,
                1,
                1,
                [
                    (104, 3, v, f, 2),
                    Z,
                    (56, 1, rng.random(), 1, 0),
                    (63, 1, v, f, 2),
                    (60, 2, 1, 1, 0),
                ],
            )
        )
    t = Experiment([rec, rec], 5)
    assert t.n == 2 * n
    assert t.pointwise()["tokens"]["copy"]["total"] == 2 * n * 63
    assert t.pointwise()["calls"]["source"]["total"] == 2 * n
    for bill in BILLS:
        a = []
        for scope in ("all", "first", "pair", "three", "question"):
            task = t.task(bill, scope, "four")
            cert, plan, dual, _ = rational(task)
            assert cert.exact
            note = proof(cert, plan, dual)
            assert inspect(task, note) == cert
            a.append(cert.high)
        assert sorted(a, reverse=True) == a


@pytest.mark.parametrize("seed", range(60))
def test_exact_repair_from_full(seed):
    """Eliminate even tiny nonzero errors, with a starting vertex independent of SciPy."""
    rng = Random(seed)
    n, k = 7, 1 + seed % 4
    s = SCALE
    v = [
        [(28 * s, *([0] * k))]
        + [
            (rng.randrange(28) * s, *(rng.choice([-s, 0, 1, s - 1, s]) for _ in range(k)))
            for _ in range(4)
        ]
        for _ in range(n)
    ]
    limits = tuple(rng.choice([s, 0, 2 * s]) for _ in range(k))
    t = Problem(v, limits)
    choices = [{0: Fraction(1)} for _ in v]
    x = start(t, choices, [Fraction(y) for y in limits])
    visited = set()
    for _ in range(256):
        basis = frozenset(x)
        assert basis not in visited
        visited.add(basis)
        anchor, matrix = columns(t, x)
        p = prices(matrix)
        attempt = enter(t, anchor, p)
        if attempt is None:
            break
        improve(t, x, anchor, matrix, attempt)
    else:
        raise AssertionError("Iteration limit")
    plan = [{} for _ in v]
    for (i, j), w in x.items():
        assert w >= 0
        if w and i < n:
            plan[i][j] = w
    assert check(t, plan, p).exact


def test_separate_intervals():
    _, _, _, a = parse(record(), 3)
    assert cheapest(a, 0) == (111, 73, 111)
    v = profile([0] * 90 + list(range(1, 11)))
    assert v["95"] == dict(positive=5, required=95, bill=15, last=5)
    assert v["100"]["bill"] == 55
    assert v["90"]["bill"] == 0
    assert sorted(shuffle(600, 0)) == list(range(600))
    assert shuffle(600, 0) != shuffle(600, 1)


@pytest.mark.parametrize(
    "change",
    [
        (115, 2, 0.4, 1, 2),
        (120, 1, 0.8, 0, 1),
        (145, 1, 0.8, 0, 2),
        (8, 0, 0.1, 1, 1),
        (1, 3, 0.2, 0, 0),
        (3, 1, float("nan"), 0, 0),
        (3, 1, float("inf"), 0, 0),
    ],
)
def test_inconsistent_grade(change):
    with pytest.raises(ValueError):
        parse(record([A, change, Z]), 3)


def test_tampering():
    e = Experiment([[record()]], 3)
    t = e.task("calls", "question", "average")
    cert, plan, p, _ = rational(t)
    note = proof(cert, plan, p)
    note["high"] = [5, 6]
    with pytest.raises(ValueError):
        inspect(t, note)
