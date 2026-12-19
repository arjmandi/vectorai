"""Check interior maxima, moving competitors and independent rational verification."""

from copy import deepcopy
from fractions import Fraction as F

import pytest

from src.menu_bound import BASE, SCALE, Problem, encode
from src.menu_search import solve
from src.union_bound import interpolate, problems, switches, verify, winners


def test_crossings_dominated_and_tied():
    lines = {0: (1, 9), 1: (5, 1), 2: (3, 5), 3: (5, 1), 4: (6, 1), 5: (8, 0)}
    assert switches(lines) == [0, F(1, 2), 1]
    assert winners(lines, F(1, 2)) == (F(11, 2), [0, 1, 2, 3])
    assert switches({0: (2, 1)}) == [0, 1]


def test_rational_price_no_rounding():
    a = Problem([[(5, 1, -1)]], (8, 19))
    b = Problem([[(10, 1, -1)]], (8, 19))
    assert interpolate(a, b, F(2, 7)) == Problem([[(45, 7, -7)]], (56, 133))
    with pytest.raises(ValueError):
        interpolate(b, a, F(1, 7))
    with pytest.raises(ValueError):
        interpolate(a, b, F(4, 3))
    with pytest.raises(ValueError):
        interpolate(a, Problem([[(5, 2, -1)]], (8, 19)), F(0))


def example():
    def e(b, r, loss=0):
        return [(b + r) * SCALE, r * SCALE, 0, 0, 0, loss * SCALE, 0]

    # The first block favors the second service, the next favors the first.
    # Best single is min(2 + 8r, 6 + 2r). Best block mixture costs 2 + 2r.
    # The last service violates a protected constraint as a single.
    panel = dict(
        setup=[0, 0, 0],
        blocks=[[e(1, 8), e(1, 2), e(1, 0, 1)], [e(1, 0), e(5, 0), e(1, 0, 1)]],
        denom=[2] * 4,
    )
    proofs = []
    record = dict(
        version=1, scale=SCALE, current=2, methods=[BASE, "B", "C"], panels=[panel], proofs=proofs
    )
    for key, task, best, ids, n in problems(record):
        *mode, r = key
        unit = r.denominator * SCALE
        cert, w, p = solve(task, unit=unit)
        assert cert.exact
        assert n == (3 if mode[:2] == ["all", "ordinary"] else 2)
        proofs.append(
            dict(
                mode=mode,
                r=encode(r),
                best=encode(best),
                ids=ids,
                fee=encode(cert.low / unit),
                weights=[[[i, encode(x)] for i, x in row.items()] for row in w],
                prices=[encode(x) for x in p],
            )
        )
    return record


def test_interior_peak_exceeds_endpoints():
    n, v = verify(example())
    assert n == 44
    assert v["current", "protected", "block", True] == (F(11, 5), F(2, 3))
    assert v["current", "protected", "mix", True][0] == 1
    assert v["all", "ordinary", "block", True][0] == 1


def test_rejects_missing_intersection_and_false_witness():
    record = example()
    for target, wrong in (
        ("r", [1, 2]),
        ("best", [1, 1]),
        ("prices", []),
        ("ids", [55]),
        ("weights", []),
        ("fee", [1, 1]),
    ):
        x = deepcopy(record)
        x["proofs"][1][target] = wrong
        with pytest.raises(ValueError):
            verify(x)
    record["proofs"].pop()
    with pytest.raises(ValueError):
        verify(record)
