from fractions import Fraction

import numpy as np
import pytest

from src.channel import (
    COST,
    NAMES,
    RULES,
    SCALE,
    SCOPES,
    Entry,
    accumulate,
    coefficients,
    evaluate,
    grouped,
    pack_policy,
    task,
    verify,
    verify_file,
    zero,
)
from src.menu_search import solve


def synthetic(mult=10):
    cases = [
        Entry(2 * mult, 1, 1, 0, 0, ((0, 0),) * 4),
        Entry(mult, 1, 2, 1, 0, ((SCALE, SCALE), (0, 0), (0, 0), (0, 0))),
        Entry(mult, 2, 1, 0, 1, ((SCALE, 0), (SCALE, 0), (SCALE, 0), (SCALE, 0))),
    ]
    blocks = [zero(), zero()]
    for idx, case in enumerate(cases):
        accumulate(blocks[idx // 2], case.rows(), case.size)
    return cases, blocks


def test_identical_assignments():
    cases, blocks = synthetic()
    denom = verify(cases, blocks)
    assert denom == (40, 40, 10, 10)
    proofs = []
    for view in SCOPES:
        for rule in RULES:
            p = task(cases, blocks, denom, view, rule)
            cert, selection, prices = solve(p, 4)
            assert cert.exact
            record = dict(view=view, rule=rule, **pack_policy(selection, prices))
            r, (low, high) = evaluate(cases, blocks, denom, record)
            assert low == high and r["exact"] == 1
            if view == "none" and rule == "strict":
                assert high == 8
            if view in ("request", "span") and rule == "strict":
                assert high == Fraction(9, 4)
            if view == "span" and rule == "protected":
                assert high == Fraction(891, 400)
            assert np.isclose(sum(r[k] for k in NAMES), 1)
            proofs.append(record)
    d = dict(
        version=1,
        unit=SCALE,
        actions=list(NAMES),
        histogram=[r.json() for r in cases],
        blocks=blocks,
        denom=denom,
        tests=proofs,
    )
    report, limits = verify_file(d)
    assert len(report) == 15 and len(limits) == 15
    with pytest.raises(ValueError):
        verify_file(dict(d, tests=proofs[:-1]))
    with pytest.raises(ValueError):
        verify_file(dict(d, denom=[1, 1, 1, 1]))
    blocks[0][1][0] += 1
    with pytest.raises(ValueError):
        verify(cases, blocks)


@pytest.mark.parametrize("seed", range(14))
def test_combine(seed):
    rng = np.random.default_rng(seed)
    cases = [
        Entry(1, int(rng.integers(1, 9)), int(rng.integers(4)), 0, 1, ((0, 0),) * 4)
        for _ in range(90)
    ]
    for view in ("none", "rank", "span", "request"):
        blocks = grouped(cases, view)
        assert sum(z[1][0] for z in blocks) == 90 * SCALE
        assert np.all([b[0] == c * v[1][0] for v in blocks for b, c in zip(v, COST, strict=True)])
        if view != "request":
            data = coefficients(cases, view)
            assert sum(n for _, n, _ in data) == 90
            assert len(data) == len(blocks)
    with pytest.raises(ValueError):
        coefficients(cases, "request")


def test_validate():
    from experiments.channel_records import bucket

    assert [bucket(i) for i in [1, 4, 5, 12, 13, 24, 25, 100]] == [0, 0, 1, 1, 2, 2, 3, 3]
    with pytest.raises(ValueError):
        bucket(0)
    with pytest.raises(ValueError):
        Entry(0, 0, 0, 0, 0, ())
    with pytest.raises(ValueError):
        Entry(1, 2, 0, 0, 0, ((0, 1),) * 4)
