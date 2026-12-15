from itertools import product

import numpy as np
import pytest

from src.forum_zoom import (
    Action,
    Seen,
    cheapest,
    deals,
    feasible,
    improvements,
    menu,
    observations,
    path,
)
from src.review_spend import SCALE


@pytest.mark.parametrize("seed", range(124))
def test_merged(seed):
    rng = np.random.default_rng(seed)
    n = 1 + int(rng.integers(64))
    m = 1 + int(rng.integers(9))
    v = rng.integers(-20, 110, size=(n, m)).astype("d") / 73
    price = rng.integers(0, 51, size=(n, m))
    cap = price.min(1).sum() + int(rng.integers(n * 19))
    z = cheapest(v, price, cap)
    # Independent dense price-axis reference.
    states = np.full(cap + 1, -np.inf)
    states[0] = 0
    score = np.rint(v * SCALE)
    for row, t in zip(score, price, strict=True):
        newer = np.full_like(states, -np.inf)
        for g, fee in zip(row, t, strict=True):
            if fee <= cap:
                newer[fee:] = np.maximum(newer[fee:], states[: cap - fee + 1] + g)
        states = newer
    at = np.arange(n)
    assert states.max() == score[at, z].sum()
    assert states.argmax() == price[at, z].sum()


@pytest.mark.parametrize("seed", range(80))
def test_rank_credit(seed):
    rng = np.random.default_rng(seed)
    n, d = 3, int(rng.choice([4, 8, 16, 32]))
    t = np.sort(rng.integers(0, 6, size=(n, d)), axis=1)[:, ::-1]
    y = rng.integers(0, 2, size=(n, d))
    ids = np.stack([rng.permutation(d) for _ in range(n)])
    # Keep baseline ties consistent with the addressed position.
    ids = np.take_along_axis(ids, np.lexsort((ids, -t), axis=1), axis=1)
    b = rng.integers(-3, 4, size=(n, d))
    v = improvements(t, b, ids, y)
    assert not v[:, 0].any()
    for j, ac in enumerate(menu(d)):
        q = ac.count
        assert np.all(path(t, b[:, :q], ac, ids) == path(t, b, ac, ids))
        for i in range(n):
            change = t[i].astype("d")
            change[:q] += b[i, :q] * ac.scale
            stop = d if ac.mix else q
            order = sorted(range(stop), key=lambda k: (-change[k], ids[i, k])) + list(
                range(stop, d)
            )
            expected = sum((y[i, k] - y[i, s]) / np.log2(2 + s) for s, k in enumerate(order[:10]))
            assert abs(v[i, j] - expected) < 3e-15


@pytest.mark.parametrize("seed", range(25))
def test_combine(seed):
    rng = np.random.default_rng(seed)
    n = 4
    k = np.array([0, 1, 1, 2, 2, 2])
    u = rng.integers(0, 16, size=(n, 6))
    fee = rng.integers(0, 8, size=(n, 3))
    fee[:, 0] = 0
    chosen = deals(u, fee, 10, k)
    assert fee[np.arange(n), k[chosen]].sum() <= 10
    assert u[np.arange(n), chosen].sum() == max(
        u[np.arange(n), list(p)].sum()
        for p in product(range(6), repeat=n)
        if fee[np.arange(n), k[list(p)]].sum() <= 10
    )


def test_opening():
    rng = np.random.default_rng(42)
    n = 6
    ids = np.stack([rng.permutation(32) for i in range(n)])
    t = rng.normal(size=(n, 32))
    fees = rng.integers(1, 300, size=t.shape)
    ranks = rng.integers(1, 100, size=(n, 32, 4))
    cap = fees[:, :12].sum()
    assert feasible(fees, cap, 32) == 8
    assert feasible(fees, 0, 4) == 0
    a = Seen.first(ids, t[:, :8], fees, fees, ranks)
    b = Seen.first(ids, -t[:, :8], fees, fees, ranks)
    assert np.all(observations(a, False) == observations(b, False))
    assert np.all(a.price()[:, 0] == fees[:, :8].sum(1))
    assert np.all(a.price()[:, -1] == 2 * fees[:, :8].sum(1))
    with pytest.raises(ValueError):
        path(t, t[:, :7], Action(8, 0.5, True), ids)
