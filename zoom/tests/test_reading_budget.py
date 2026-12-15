from itertools import combinations, permutations

import numpy as np
import pytest

from src.reading_budget import audit, complete_order, cumulative, log_wait


def key(n, seed):
    rng = np.random.default_rng(seed)
    scores = rng.normal(size=n)
    lengths = rng.integers(1, 180, n)
    return rng, scores, lengths


@pytest.mark.parametrize("seed", range(118))
def test_all_cardinalities_one_order(seed):
    n = 2 + seed % 5
    rng, s, c = key(n, seed)
    scale = rng.uniform(100, 300)
    temp = rng.uniform(0.25, 2)
    order = complete_order(s, c, scale, temp)
    all_orders = np.asarray(list(permutations(range(n))))
    cost = c[all_orders].cumsum(1)
    loc = np.argsort(all_orders, axis=1)
    index = np.where((all_orders == order).all(1))[0][0]
    for h in range(1, n + 1):
        a = np.array(list(combinations(range(n), h)))
        p = np.exp(s[a].sum(1) / temp)
        p /= p.sum()
        last = loc[:, a].max(2)
        value = np.exp(-np.take_along_axis(cost, last, 1) / scale) @ p
        assert np.isclose(value[index], value.max(), rtol=0, atol=1.0e-12)


@pytest.mark.parametrize("seed", range(45))
def test_whole_prefix(seed):
    rng = np.random.default_rng(seed)
    w = rng.integers(1, 130, (8, 20))
    n = rng.integers(1, 5, size=8)
    hits = rng.integers(0, (1 << n)[:, None], size=w.shape)
    caps = [0, 5, 50, 128, 300, 1000, 10000]
    stats, avg, _ = audit(w, hits, n, caps, 100)
    for i in range(len(n)):
        vals = []
        for k in range(21):
            count = 0
            for hit in hits[i, :k]:
                count |= int(hit)
            total = w[i, :k].sum()
            seen = count.bit_count()
            vals.append(
                dict(
                    full=seen == n[i],
                    fraction=seen / n[i],
                    any=seen > 0,
                    words=total,
                    shown=k,
                    empty=k == 0,
                )
            )
        for cap in caps:
            which = max(j for j, v in enumerate(vals) if v["words"] <= cap)
            for tag, truth in vals[which].items():
                assert stats[cap][tag][i] == truth
        remain = [np.exp(-v["words"] / 100) for v in vals] + [0.0]
        prob = -np.diff(remain)
        for tag in vals[0]:
            assert np.isclose(avg[tag][i], sum(a * v[tag] for v, a in zip(vals, prob, strict=True)))


@pytest.mark.parametrize("par", [-1, 0, np.inf, np.nan])
def test_bad(par):
    with pytest.raises(ValueError):
        log_wait([1, 2], par)
    with pytest.raises(ValueError):
        complete_order([1, 2], [2, par])
    with pytest.raises(ValueError):
        complete_order([1, 2], [1, 1], 1, par)


def test_overflow():
    assert np.isfinite(log_wait([0.01, 1, 1e6], 0.5)).all()
    with pytest.raises(ValueError):
        cumulative([[1, 2]], [[0, 4]], [2])
    with pytest.raises(ValueError):
        cumulative([[1, -1]], [[0, 0]], [1])
    with pytest.raises(ValueError):
        cumulative([[1, 1]], [[0]], [1])
