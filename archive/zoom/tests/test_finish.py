from itertools import combinations, product

import numpy as np
import pytest

from src.finish import NAMES, capture, predict, purchase
from src.finish_counts import counts, cues, inputs, match
from src.review_spend import SCALE


@pytest.mark.parametrize("seed", range(80))
def test_first_complete_arrival_with_absence(seed):
    g = np.random.default_rng(seed)
    n = 7
    z = g.normal(size=n)
    x = g.integers(0, 5, n)
    m = np.arange(4)[:, None] >= x
    pairs = [(h, k) for h in range(1, 5) for k in range(h + 1)]
    p = g.random(len(pairs))
    p /= p.sum()
    hard = counts(np.array([5 * h + k for h, k in pairs]), p[None])
    result = predict(z[None], hard, m[None])
    a, f, u = np.zeros(5), np.zeros(4), np.zeros(n)
    for (h, k), chance in zip(pairs, p, strict=True):
        groups = list(combinations(range(n), k))
        scores = [np.exp(z[list(q)].sum()) for q in groups]
        for q, prob in zip(groups, scores / np.sum(scores), strict=True):
            mass = prob * chance
            a[max(x[list(q)]) if k == h else 4] += mass
            f += mass * m[:, list(q)].sum(1) / h
            u[list(q)] += mass
    np.testing.assert_allclose(result.site[0], u, atol=1e-12)
    np.testing.assert_allclose(result.fractional[0], f, atol=1e-12)
    np.testing.assert_allclose(result.arrival[0], a, atol=1e-12)
    np.testing.assert_allclose(result.cumulative[0], a[:4].cumsum(), atol=1e-12)
    assert all((np.diff(result.values(k)) >= -1e-12).all() for k in NAMES)
    with pytest.raises(ValueError):
        result.values("truth")


@pytest.mark.parametrize("seed", range(96))
def test_cap_covers_whole_requests(seed):
    g = np.random.default_rng(seed)
    n = g.integers(1, 7)
    w = g.integers(1, 9, (n, 3))
    v = g.uniform(-1, 1, (n, 3))
    u = np.rint(v * SCALE).astype(int)
    a = purchase(v, w)
    ix = np.arange(n)
    cost = int(w[:, 1].sum())
    best = max(
        (int(u[ix, t].sum()), -int(w[ix, t].sum()))
        for t in product(range(3), repeat=n)
        if w[ix, t].sum() <= cost
    )
    assert (u[ix, a].sum(), -w[ix, a].sum()) == best


@pytest.mark.parametrize("seed", range(60))
def test_reuse_only_if_paid_on_the_same_request(seed):
    g = np.random.default_rng(seed)
    src = np.array([g.permutation(12)[:6] for _ in range(5)])
    dst = np.array([g.permutation(14)[:8] for _ in range(5)])
    w = g.random(dst.shape) < seed / 60
    matched, origin, extras = match(src, dst, w)
    assert np.array_equal(src[matched[0], origin], dst[matched])
    assert all(dst[i, k] not in src[i] for i, k in zip(*extras, strict=True))
    seen = np.zeros_like(w, int)
    seen[matched] += 1
    seen[extras] += 1
    assert np.array_equal(seen, w)


def test_illegal_values():
    assert capture([0, 1, 1], 1).tolist() == [False, True, False]
    assert capture([1, 1], 0).sum() == 0
    with pytest.raises(ValueError):
        capture([0, 2], 3)
    with pytest.raises(ValueError):
        counts([5, 6, 8], [[0.1, 0.1, 0.8]])
    with pytest.raises(ValueError):
        purchase([[1, 2]], [[200, 201]], 199)
    with pytest.raises(ValueError):
        match([[0, 0]], [[0, 1]], [[True, False]])
    with pytest.raises(ValueError):
        predict([[0] * 5], np.zeros((1, 5, 5)), np.array([[[True] * 5, [False] * 5]]))
    with pytest.raises(ValueError):
        inputs(["a"], np.zeros((2, 512)))
    with pytest.raises(ValueError):
        cues("???")
    assert np.isfinite(inputs(["Who is there?"], np.ones((1, 512)))).all()
