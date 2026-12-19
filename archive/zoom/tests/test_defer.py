from itertools import product

import numpy as np
import pytest

from src.defer import FAMILIES, Policy, acquire, fixed, itinerary, menu, resolve
from src.guten_inspect import Atoms, full


def reference(policy, s, t):
    limit = policy.maximum
    floor = policy.minimum
    if policy.family == "fixed":
        return floor
    k = floor
    while k < limit:
        if policy.family == "initial":
            threshold = s[0]
        else:
            last = floor if policy.family == "second" else k
            threshold = max(min(t[u], s[u] + 2) for u in range(last))
        if s[k] < threshold - policy.step / 4:
            break
        k += 1
    return k


def test_all_policies_and_independent_reference():
    rng = np.random.default_rng(42)
    a = rng.integers(-15, 8, (9, 32)) * 0.25
    b = rng.normal(size=a.shape) * 2
    a[0] = 0
    b[0] = 10
    a[1, 2:] = -15
    a[1, :2] = [0.0, 1.0]
    choices = menu() + [fixed(i) for i in range(33)]
    assert len({k.name for k in choices}) == 339
    for p in choices:
        seen = np.zeros_like(a, "i2")

        def fetch(i, j, track=seen):
            assert not track[i, j].any()
            track[i, j] = track.max() + 1
            return b[i, j]

        bill = acquire(p, a, fetch)
        assert np.array_equal(bill.turns, seen)
        assert np.array_equal(bill.score, np.where(seen > 0, np.minimum(b, a + 2), a))
        for i, k in enumerate(bill.counts):
            order = bill.order[i]
            assert list(order) == sorted(range(32), key=lambda j, r=i: -a[r, j])
            s = a[i, order]
            t = b[i, order]
            n, ends = itinerary(p, s, t.__getitem__)
            assert k == n == reference(p, s, t)
            assert np.array_equal(np.flatnonzero(seen[i]), np.sort(order[:k]))
            assert list(seen[i, order[:k]]) == [
                u + 1
                for u, (x, y) in enumerate(zip((0, *ends), ends, strict=False))
                for _ in range(x, y)
            ]


@pytest.mark.parametrize("kind", FAMILIES)
def test_decision_is_insulated_from_unpaid_changes(kind):
    s = np.array([[1.0, 0.0, -1.0, -2.0, -3.0]])
    t = np.array([[2.0, 1.0, 1.0, 1.0, 1.0]])
    rule = Policy(kind, 1, 5, 0)
    for value in (1e7, -1e8):
        t[:, 1:] = value

        def ask(i, j, replies=t):
            assert j.tolist() == [0]
            return replies[i, j]

        bill = acquire(rule, s, ask)
        assert bill.counts.tolist() == [1]
        assert bill.score.tolist() == [[2.0, 0.0, -1.0, -2.0, -3.0]]


def test_second_can_commit_more_than_one_at_once():
    s = np.array([2.0, 0.7, 0.5, -1.0, -3.0])
    t = np.array([0.3, 1.9, -1.0, -2.0, -3.0])
    assert itinerary(Policy("second", 1, 5, 0), s, t.__getitem__) == (3, (1, 3))
    assert itinerary(Policy("next", 1, 5, 0), s, t.__getitem__) == (2, (1, 2))
    assert itinerary(Policy("initial", 1, 5, 0), s, t.__getitem__) == (1, (1,))


@pytest.mark.parametrize("min_size,max_size", [(1, 1), (1, 4), (3, 12)])
@pytest.mark.parametrize("seed", range(5))
def test_late_expansion_is_exact_on_overlapping_phrases(min_size, max_size, seed):
    rng = np.random.default_rng(seed)
    q = 10
    k = int(rng.integers(min_size, max_size + 1))
    n = 21
    widths = (2, 7, 10)
    s = rng.integers(-4, 7, (q, k)).astype(float)
    s[0] = -200
    a = rng.integers(0, n, s.shape)
    b = rng.integers(a + 1, n + 1)
    drawn = {}
    for i, j in product(range(q), range(k)):
        legal = [
            (x, y)
            for x in range(n)
            for y in range(x + 1, n + 1)
            if 2 * a[i, j] <= x + y - 1 < 2 * b[i, j]
        ]
        count = int(rng.integers(0, len(legal) + 1))
        spans = np.array(legal, "i4")[rng.choice(len(legal), count, replace=False)]
        drawn[i, j] = spans

    def terms(i, j, c):
        rows = []
        for r, v, y in zip(i, j, c, strict=True):
            loc = drawn[r, v]
            rows.append(Atoms(loc, np.full(len(loc), y // (len(loc) + 1), "i8")))
        return rows

    usage = np.zeros(s.shape, "i2")

    def pay(i, j, c):
        assert not usage[i, j].any()
        usage[i, j] += 1
        return terms(i, j, c)

    lazy = resolve(a, b, n, s, pay, widths=widths)
    complete = resolve(a, b, n, s, terms, widths=widths, eager=True)
    assert np.array_equal(usage, lazy.turns > 0)
    assert np.array_equal(lazy.starts, complete.starts)
    assert np.array_equal(lazy.gains, complete.gains)
    assert (lazy.steps <= k + 1).all()
    assert not usage[0].any()
    for i, answer in enumerate(lazy.answers):
        atoms = terms([i] * k, range(k), lazy.credit[i])
        assert full(atoms, n, widths).same(answer)
        single = resolve(
            a[i : i + 1],
            b[i : i + 1],
            n,
            s[i : i + 1],
            lambda r, c, p, row=i: terms(r + row, c, p),
            widths=widths,
        )
        assert single.answers[0].same(answer)


def test_late_expansion_avoids_unused_paid_and_initial_regions():
    a = np.array([[0, 25, 50, 75]])
    b = a + 10
    s = np.array([[5.0, 1.0, 1.0, 2.0]])

    def pay(i, j, m):
        assert i.tolist() == j.tolist() == [0]
        return [Atoms(np.array([[1, 2]], "i4"), m)]

    z = resolve(a, b, 100, s, pay, widths=(3, 8, 11))
    assert z.turns.tolist() == [[1, 0, 0, 0]]
    assert z.steps.tolist() == [2]


def test_empty_and_malformed_requests():
    with pytest.raises(ValueError):
        acquire(fixed(3), np.ones((2, 2)), lambda *_: None)
    with pytest.raises(ValueError):
        acquire(fixed(1), np.ones((2, 2)), lambda *_: [np.nan, 1])
    with pytest.raises(ValueError):
        resolve(np.zeros((1, 1), "i4"), np.ones((1, 1), "i4"), 300, np.zeros((1, 1)), lambda *_: [])
