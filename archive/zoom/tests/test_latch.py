"""Exercise prefix commitments and both fast layouts against exact recurrence."""

import itertools
from fractions import Fraction

import numpy as np
import pytest

from src.latch import MODES, NEW, RANGE, Reader, available, commits, schedule, schedule_check
from src.native import extension
from src.rates import direct, endpoints, exact
from src.rates_clock import prices


def optimum(w, p):
    return endpoints(direct(w, p)[1])


def arrays(rows):
    x = np.asarray(list(itertools.chain.from_iterable(rows)), "f").reshape(-1, 2)
    ptr = np.cumsum([0, *(len(row) // 2 for row in rows)], dtype="i")
    return x, ptr


def expected(rows, ptr, p):
    vals = np.broadcast_to(p, (len(rows),))
    choices = [optimum(w, t) for w, t in zip(rows, vals, strict=True)]
    edge = np.cumsum([0, *map(len, choices)], dtype="i")
    result = np.array([k + 2 * int(ptr[r]) for r, c in enumerate(choices) for k in c], "i")
    return edge, result


def compare(pair, ref):
    for x, y in zip(pair, ref, strict=True):
        assert x.dtype == np.int32 and x.shape == y.shape and np.array_equal(x, y)


def verify(rows, fees, floor):
    x, p = arrays(rows)
    lib = extension("latch")
    heads = [lib.Index(x, p, f, lo) for f in (True, False) for lo in (-np.inf, floor)]
    for cost in fees:
        a = np.asarray(cost, "d").reshape(-1)
        ref = expected(rows, p, a)
        compare(lib.online(x, p, a)[:2], ref)
        for obj in heads:
            check, ids, complex_ = obj.read(a)
            compare((check, ids), ref)
            assert complex_ == np.sum(np.diff(check) > 2)
            assert obj.bytes(False) <= obj.bytes(True)


@pytest.mark.parametrize("price", [-2, -1, 0, 1, 2])
def test_pending_at_any_prefix(price):
    for n in range(4):
        for w in itertools.product((-1, 0, 1), repeat=2 * n):
            seen = tuple(commits(w, price))
            assert tuple(v for _, v in seen) == optimum(w, price)
            for time, v in seen:
                assert v < time <= len(w)
                if time < len(w):
                    for suffix in [(-8,), (0,), (8,), (-17, 7, 0)]:
                        more = w[: time + 1] + suffix
                        if len(more) % 2:
                            more = (*more, 1)
                        assert v in optimum(more, price)


@pytest.mark.parametrize("n", range(5))
def test_exhaustive(n):
    rows = list(itertools.product((-1, 0, 1), repeat=2 * n))
    verify(rows, [*range(-2, 3), np.resize([-1.0, 0.0, 1.0], len(rows))], -2.0)


def test_adjacent_extreme_prices():
    tiny = float(np.nextafter(np.float32(0), np.float32(1)))
    huge = float(np.finfo("f").max)
    g = np.random.default_rng(582)
    values = np.asarray([tiny, -tiny, -huge, huge, -1.0, 1.0, 0.0, 2.0**-120])
    rows = [tuple(g.choice(values, 2 * i)) for i in range(10) for _ in range(2)]
    for a in values:
        for b in values:
            s = float(exact(a) + exact(b))
            fees = [np.nextafter(s, -np.inf), s, np.nextafter(s, np.inf)]
            verify(rows, fees, fees[0])


def test_huge_value_cannot_hide_a_later_commit():
    row = (float(np.finfo("f").max), 1.0, 0.5, 0.5)
    assert optimum(row, 0.25) == (0, 1, 2, 3)
    verify([row], [0.25, 0.5, 0.999, 1.0], 0.25)


def test_long_ties_empty_and_disconnected_rows():
    rows = [(), (5, -9, -9, 6), (), (1, 1) * 1000, (0, 1), ()]
    verify(rows, [-2, 0, 1, 1.5, 2, 6, 11], -2.0)
    verify([], [-2, 1], -2.0)


@pytest.mark.parametrize("name", NEW)
def test_shape_and_storage(name):
    x, p = arrays([(), (1, 1), (2, 0, 1, -3, -1, 8), (1, 3)])
    r = Reader(x, p, name)
    fees = schedule("independent", 0, 4)
    t = extension("rates").field(x, p)[0]
    for v in fees:
        compare(r.read(v), schedule_check(t, p, v))
    if name != "online":
        ref = r.read(fees[0])
        x.fill(np.nan)
        p[:] = -1
        compare(r.read(fees[0]), ref)
    with pytest.raises(ValueError):
        r.read(np.array([np.nan]))
    with pytest.raises(ValueError):
        r.read(np.array([2.0, 1.0]))
    if name in RANGE:
        with pytest.raises(ValueError):
            r.read(np.array([np.nextafter(-2.0, -3.0)]))


def test_ties_and_commit_event_order():
    assert tuple(commits([4, 4, 4, 2], 7)) == ((1, 0), (2, 1))
    assert tuple(commits([4, 4, 2, 4], 7)) == ((1, 0), (4, 1))
    row = [Fraction(1, 3), Fraction(2, 3)]
    assert not list(commits(row, 1))
    with pytest.raises(ValueError):
        list(commits([4], 1))
    with pytest.raises(ValueError):
        list(commits([1, np.inf], 1))


@pytest.mark.parametrize("mode", MODES)
def test_exposure(mode):
    p = schedule(mode, 0, 103)
    assert set(NEW) <= set(available(mode))
    assert np.array_equal(p, schedule(mode, 0, 103))
    assert np.all(np.sort(p, axis=0) == np.sort(prices())[:, None])
    if mode == "independent":
        assert p.shape == (257, 103)
        assert not np.array_equal(p[0], p[1])
    else:
        assert np.array_equal(p[:, 0], np.array(prices()))


@pytest.mark.parametrize("needle", [np.nan, np.inf, -np.inf])
def test_rejections(needle):
    bad = np.array([[1.0, 2.0], [1.0, needle]], "f")
    lib = extension("latch")
    p = np.array([0, 2], "i")
    fee = np.array([0.0], "d")
    with pytest.raises(ValueError):
        lib.online(bad, p, fee)
    with pytest.raises(ValueError):
        lib.Index(bad, p, True, 0.0)
    bad[1, 1] = 0.0
    with pytest.raises(ValueError):
        lib.Index(bad, np.array([0, 2, 1, 2], "i"), False, -np.inf)
    with pytest.raises(ValueError):
        lib.Index(bad, p, False, np.inf)
