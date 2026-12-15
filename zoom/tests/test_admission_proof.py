"""Independent enumeration of review subsets, endpoint outcomes and stable ties."""

import itertools

import numpy as np
import pytest

from src.admission_proof import certificate, quotas, run


def select(c, x, caps, nested):
    order = sorted(range(len(x)), key=lambda i: (-x[i], i))
    keep = set()
    out = []
    for b in caps:
        if not nested:
            keep = set()
        room = b - sum(c[i] for i in keep)
        for i in order:
            if i not in keep and c[i] <= room:
                room -= c[i]
                keep.add(i)
        out.append(tuple(sorted(keep)))
    return tuple(out)


def optimal(c, f, a, b, x, caps, nested):
    target = select(c, x, caps, nested)
    best = sum(f)
    forced = np.ones(len(f), bool)
    # Test every possible subset, not just the specific cover found by the solver.
    for plan in itertools.product((0, 1), repeat=len(f)):
        costs = [(x[i],) if i >= len(f) or plan[i] else (a[i], b[i]) for i in range(len(x))]
        if all(select(c, t, caps, nested) == target for t in itertools.product(*costs)):
            best = min(best, sum(u * v for u, v in zip(plan, f, strict=True)))
            forced = np.logical_and(forced, plan)
    mask = np.array([[i in level for i in range(len(c))] for level in target])
    return mask, best, forced


@pytest.mark.parametrize("seed", range(320))
def test_minimum(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(1, 11)
    m = rng.integers(1, min(n, 7) + 1)
    c = rng.integers(1, 9, n)
    f = rng.integers(1, 60, m)
    a = rng.integers(-4, 3, n)
    b = a.copy()
    b[:m] += rng.integers(0, 7, m)
    x = rng.integers(a, b + 1)
    caps = sorted(rng.choice(np.arange(1, 23), rng.integers(1, 6), replace=False))
    nested = bool(seed % 2)
    result = certificate(c[None], f[None], a[None], b[None], x[None], caps, nested)
    target, v, forced = optimal(c, f, a, b, x, caps, nested)
    assert np.array_equal(result.show[0], target)
    assert result.tokens[0] == v and result.paid[0] @ f == v and result.open[0] == 0
    assert np.array_equal(result.mandatory[0], forced)
    assert np.all(result.paid <= result.involved)
    assert np.all(forced <= result.greedy[0])
    for mask in (result.paid[0], result.greedy[0]):
        fields = [(x[i],) if i >= m or mask[i] else (a[i], b[i], x[i]) for i in range(n)]
        for t in itertools.product(*fields):
            assert select(c, t, caps, nested) == select(c, x, caps, nested)


@pytest.mark.parametrize("seed", range(52))
def test_adaptive(seed):
    rng = np.random.default_rng(4332 + seed)
    n = rng.integers(1, 65)
    m = rng.integers(1, min(n, 32) + 1)
    q = 7
    f = rng.integers(1, 500, (q, m))
    c = rng.integers(1, 24, (q, n))
    lo = rng.integers(-3, 6, (q, n))
    hi = lo.copy()
    hi[:, :m] += rng.integers(0, 9, (q, m))
    mid = (hi + lo) / 2.0
    x = rng.integers(lo, hi + 1)
    caps = [1, 4, 10, 15, 28, 44, 55]
    nested = bool(seed % 2)
    best = certificate(c, f, lo, hi, x, caps, nested)
    for name in ("minimum", "greedy", "unit", "width", "priority", "upper", "lower", "all"):
        seen = np.zeros((q, m), bool)

        def get(a, b, seen=seen):
            assert not seen[a, b].any()
            seen[a, b] = True
            return x[a, b]

        v = run(c, f, lo, hi, mid, caps, get, name, seed % 5, nested)
        assert np.array_equal(v.paid, seen)
        assert np.array_equal(v.show, best.show)
        assert np.all((f * seen).sum(1) >= best.tokens)
        assert np.all(v.rounds <= m)
        if name == "all":
            assert seen.all()
        assert v.messages[:, 2].sum() == f[seen].sum()
    ideal = run(c, f, lo, hi, x, caps, lambda a, b: x[a, b], nested=nested)
    assert ideal.rounds.max() <= 1
    assert np.array_equal(ideal.paid, best.paid)


def test_ties_free_and_skips():
    # A ten-word item blocks a later six-word item, but not a two-word addition.
    cost = [[10, 6, 2]]
    fee = [[1, 4, 9]]
    lo = [[2, 1, -1]]
    hi = [[5, 3, 1]]
    x = [[2, 2, 1]]
    out = certificate(cost, fee, lo, hi, x, [12])
    assert out.show.tolist() == [[[True, False, True]]]
    assert out.paid.tolist() == [[False, True, False]]
    assert quotas(cost, [12], out.show).tolist() == [[12]]
    frozen = certificate(cost, fee, x, x, x, [1, 20])
    assert frozen.tokens[0] == 0
    with pytest.raises(ValueError):
        certificate(cost, fee, x, x, x, [1, 1])
    with pytest.raises(ValueError):
        certificate(cost, fee, lo, hi, [[2, 2, 2]], [7])
    with pytest.raises(ValueError):
        certificate(cost, [[2, 3]], lo, hi, x, [8])
    with pytest.raises(ValueError):
        run(cost, fee, lo, hi, x, [12], lambda a, b: b + 11)
