from fractions import Fraction
from itertools import combinations, product
from math import inf

import numpy as np
import pytest

from src.velocity_risk import Account, Tail, allocate, errors, fixed, stream


def example():
    return Tail.from_stories([[1] + [-inf] * 9] * 2 + [[-inf]] * 57, 0.01)


def test_tied_confidence():
    t = example()
    assert t.available(10, 1) == 4 and t.available(10, 1.001) == 6
    assert t.threshold(10, 4) == -inf and t.threshold(10, 5) == 1
    assert t.threshold(10, 7) == inf and t.threshold(1, 1) == inf
    assert not t.whole(1e8)
    scores = [1] * 10 + [3] * 10
    costs = [5] * 10 + [3] * 10
    # At minimum 1 we can select 8; at minimum 3 we can select the ten expensive scores only.
    assert allocate(t, scores, costs) == (tuple(range(8)), 40)
    first = Account(t, 10)
    assert first.offer(0, 1.0)
    assert first.offer(3, 1e9) and first.offer(5, 1000.0) and first.offer(1, 44)
    assert not first.offer(6, 1e50)
    assert first.low == 1.0


def brute(tail, scores, costs):
    n = len(scores)
    opt = (0, 0)
    for k in range(1, n + 1):
        for chosen in combinations(range(n), k):
            score = min(scores[i] for i in chosen)
            if k <= tail.available(n, score):
                opt = max(opt, (sum(costs[i] for i in chosen), k))
    return opt


@pytest.mark.parametrize("seed", range(140))
def test_exact_budget(seed):
    rng = np.random.default_rng(seed + 76)
    hist = [rng.choice([-inf, 0, 1, 2, 3], rng.integers(1, 9)) for _ in range(1 + seed % 9)]
    alpha = Fraction(int(rng.integers(1, 20)), 20)
    t = Tail.from_stories(hist, alpha)
    n = 1 + seed % 11
    x = rng.integers(-2, 6, size=n)
    z = rng.integers(0, 10, size=n).tolist()
    ids, opt = allocate(t, x, z)
    assert (opt, len(ids)) == brute(t, x, z)
    for v in x:
        excess = sum(Fraction(int((a >= v).sum()), len(a)) for a in hist)
        assert Fraction(t.charge(v), t.scale) == excess
        assert t.whole(v) == (excess + 1 <= (len(hist) + 1) * alpha)
        for k in range(1, n + 1):
            valid = excess + Fraction(k, n) <= (len(hist) + 1) * alpha
            assert (t.available(n, v) >= k) == valid
            assert (v > t.threshold(n, k)) == valid


def count_miss(pred, chosen):
    full = np.column_stack([pred, np.zeros(len(chosen), int)])
    return Fraction(int(np.count_nonzero(full[np.arange(len(chosen)), chosen])), len(chosen))


@pytest.mark.parametrize("seed", range(90))
def test_any_routing(seed):
    # Every story gets to be the new story once. Mix many policies in one test.
    rng = np.random.default_rng(seed + 279)
    batch = []
    for _ in range(2 + seed % 15):
        n = int(rng.integers(1, 15))
        s = rng.integers(-4, 7, size=(n, 4))
        predicted = rng.integers(2, size=s.shape)
        batch.append((s, predicted, errors(s, predicted, np.zeros(n, int))))
    alpha = Fraction(seed % 20 + 1, 21)
    miss = Fraction()
    for i, (scores, pred, _) in enumerate(batch):
        tail = Tail.from_stories([a for j, (_, _, a) in enumerate(batch) if i != j], alpha)
        routes = [fixed(tail, scores), *[stream(tail, scores, q) for q in (0, 0.5, 1)]]
        for j in range(4):
            ids, _ = allocate(tail, scores[:, j], rng.integers(1, 8, len(scores)).tolist())
            active = np.full(len(scores), 4)
            active[list(ids)] = j
            routes.append(active)
        # Allow even an adversary to pick the worst legal route.
        miss += max(count_miss(pred, r) for r in routes)
    assert miss <= len(batch) * alpha


def test_all_two_level_patterns():
    # Up to three works with different sizes. Wrong answers have confidence 0 or 1.
    for values in product([-inf, 0, 1], repeat=5):
        h = [values[:1], values[1:3], values[3:]]
        miss = Fraction()
        for i, v in enumerate(h):
            t = Tail.from_stories(h[:i] + h[i + 1 :], Fraction(1, 3))
            ids, _ = allocate(t, [1 if c == -inf else c for c in v], [1] * len(v))
            miss += Fraction(sum(v[j] != -inf for j in ids), len(v))
        assert miss <= 1


def test_invalid():
    t = example()
    acct = Account(t, 4)
    assert acct.offer(1, 100)
    for fail in (
        lambda: acct.offer(1, 200),
        lambda: acct.offer(-1, 1),
        lambda: acct.offer(0, inf),
        lambda: t.threshold(1, 2),
        lambda: Account(t, 0),
        lambda: Tail.from_stories([[inf]], 0.1),
        lambda: Tail.from_stories([[]], 0.1),
        lambda: allocate(t, [1], [0.5]),
        lambda: allocate(t, [inf], [1]),
        lambda: stream(t, [[1]], 1.5),
        lambda: errors([[1]], [[1, 2]], [1]),
    ):
        with pytest.raises(ValueError):
            fail()
