from dataclasses import replace
from itertools import combinations

import pytest

from src.ceiling import (
    ONE,
    STOP,
    Event,
    Q,
    Site,
    bayes,
    certify,
    excess,
    expectation,
    measures,
)
from src.ceiling_cases import example, random_case
from src.separator import Test, bisect, clipped, intersect


def all_intersections(test):
    knots = sorted(
        {test.lo, test.hi, *[y for law in test.case.laws for _, y in law if test.lo < y < test.hi]}
    )
    probes = set(knots)
    for a, b in zip(knots, knots[1:], strict=False):
        lines = [test.support(a, i) for i in range(1, test.case.all + 1)]
        for p, q in combinations(lines, 2):
            if p.slope != q.slope and a <= intersect(p, q) <= b:
                probes.add(intersect(p, q))
    return min(test.oracle(t).value for t in probes)


@pytest.mark.parametrize("seed", range(64))
def test_exact(seed):
    items = random_case(7300 + seed, 2 + seed % 3, 3, seed % 2 == 0)
    price = Q(1 << (seed % 7), 128)
    actual = bayes(items, price)
    test = Test(items, price)
    record = test.solve()
    info = test.apply(record)
    assert record.y == all_intersections(test)
    prior = measures(test.case, certify(test.case))
    assert actual.value <= test.previous() <= prior["charged"]
    assert actual.value <= test.free() <= prior["free"]
    assert actual.value <= info["separator"] <= test.free()
    assert actual.value <= info["path"]
    if info["certified"]:
        assert STOP in actual.optimal
    if prior["charged"] == prior["stop"]:
        assert info["certified"]
    flat = Test(items, price, flat=True)
    ref = flat.solve()
    assert ref.y >= record.y
    assert flat.apply(ref)["separator"] >= actual.value
    for steps in (0, 1, 3, 8):
        scale = ONE / min(test.case.fees)
        lo, hi = bisect(test.lo, test.hi, test.oracle, steps, scale)
        assert lo <= record.y <= hi
        assert hi - lo <= scale * (test.hi - test.lo) / 2 ** (steps + 1)


@pytest.mark.parametrize("seed", range(23))
def test_clip(seed):
    site = random_case(seed, 1, 4)[0]
    a = site.prior * site.before
    law = site.law
    for x in (Q(0), Q(1, 100), Q(1, 4), excess(law, a), excess(law, a) / 2, 3 * excess(law, 0)):
        bounded = clipped(law, a, x)
        for t in {Q(0), a, *[s for _, s in law], *[s for _, s in bounded]}:
            assert max(a, t, t + excess(law, t) - x) == expectation([bounded], t)


def test_ties_and_tampering():
    a = Site(Q(1, 3), 1, (Event(1, 1, 1, 2),))
    for k in (0, 1, 2, 3):
        visited = Test((a, a, a), Q(1, 4), Q(k, 3))
        report = visited.solve()
        assert visited.lo == visited.hi
        assert report.calls == 1
        visited.apply(report)
    c = Test(example(), Q(1, 32))
    r = c.solve()
    for data in (
        replace(r, x=Q(3)),
        replace(r, y=r.y + 1),
        replace(r, supports=()),
        replace(r, supports=(replace(r.supports[0], value=7),)),
    ):
        with pytest.raises(ValueError):
            c.verify(data)
    with pytest.raises(ValueError):
        c.joint((10, 20))
    for price in (Q(0), Q(1, 12), Q(1)):
        d = Test(example()[1:], price)
        rec = d.solve()
        assert d.apply(rec)["certified"]


def test_strictly_inconclusive():
    # Checking either address is enough to choose a best answer. The other
    # may change its own score without improving expected utility. The path lower
    # price can still make a redundant pair look promising.
    sites = (Site(Q(1, 2), 1, (Event(Q(1, 2), 0, 1, 1), Event(Q(1, 2), 1, 1, 1))),) * 2
    price = Q(9, 32)
    assert bayes(sites, price).optimal == (STOP,)
    test = Test(sites, price)
    assert not test.apply(test.solve())["certified"]
    assert not Test(example(), Q(1, 32)).apply(Test(example(), Q(1, 32)).solve())["certified"]
