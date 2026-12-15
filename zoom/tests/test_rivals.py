from itertools import product

import numpy as np
import pytest
from test_recovery import Model, example

from src.radius import ALL
from src.recovery import Context, norm
from src.rival_field import coarsen, estimates, solve
from src.rivals import BINS, Last, sample, slate


@pytest.mark.parametrize("seed", range(118))
def test_laws(seed):
    g = np.random.default_rng(seed)
    m = int(g.integers(1, 5))
    k = int(g.integers(1, 4))
    n = 2
    scores = np.sort(g.integers(-2, 3, (n, m, k)), axis=2)
    w = g.random((n, m, k, 3))
    w /= w.sum((2, 3), keepdims=True)
    mask = g.random((n, m)) > 0.1
    mask[:, 0] = True
    answer = solve(scores, w, mask)
    reference = np.zeros_like(answer)
    for i in range(n):
        include = np.flatnonzero(mask[i])
        for atoms in product(range(k * 3), repeat=len(include)):
            weight = 1.0
            best = (-1.0e6, 0)
            for j, a in zip(include, atoms, strict=True):
                h, d = divmod(a, 3)
                weight *= w[i, j, h, d]
                if (scores[i, j, h], -j) > best:
                    best = (scores[i, j, h], -j)
                    row = (i, j, d)
            reference[row] += weight
    np.testing.assert_allclose(answer, reference, atol=2.0e-14)


class Categorical:
    classes_ = np.array([0, 2, 7, 12, 24, 46, 47])

    def predict_proba(self, x, thread_count):
        raw = 1.5 + np.sin(x[:, :7].astype("d"))
        return raw / raw.sum(1, keepdims=True)


def prep(seed):
    g, a = example(seed, n=13)
    c = Context(a)
    raw = g.normal(size=(*c.costs.shape, 5)).astype("f")
    raw[:, :, :, 0] = g.integers(0, 6, c.costs.shape)
    raw[:, :, :, 1] = raw[:, :, :, 0] + g.integers(1, 4, c.costs.shape)
    models = {k: Model() for k in ("solo", "others", "solo_grade", "others_grade", *ALL)}
    models.update(cheap=Categorical(), paid=Categorical())
    center = {k: np.arange(16) - 8.0 for k in ("cheap", "paid")}
    return g, c, raw, models, center


@pytest.mark.parametrize("seed", range(44))
def test_visibility(seed):
    g, c, raw, models, center = prep(seed)
    w, follow = next(sample(c, g, 1))
    seen = np.zeros_like(c.costs)

    def pay(i, j, v):
        np.add.at(seen, (i, j, v - 1), 1)
        return raw[i, j, v - 1]

    obs = Last.acquire(c.a, w, follow, pay)
    valid, rank, v, items, _, mask = slate(obs)
    choice, prob, _ = estimates(obs, models, models, center)
    raw[seen == 0] = np.nan
    assert (seen <= 1).all()
    after, _, _ = estimates(Last.acquire(c.a, w, follow, pay), models, models, center)
    assert (seen <= 2).all()
    for key, p in choice.items():
        np.testing.assert_array_equal(p, after[key])
        assert valid[c.r, p].all()
        if not key.startswith("raw_"):
            assert mask[c.r, p].all()
    assert np.isfinite(items[valid]).all()
    assert ((prob["field16"] >= 0) & (prob["field16"] <= 1 + 1e-8)).all()


@pytest.mark.parametrize("seed", range(12))
def test_complete(seed):
    g, c, raw, models, center = prep(seed)
    w = c.literal(g.integers(0, 4, c.n))
    y = np.full_like(c.full, 4)
    y[c.r[w == 4], c.first[w == 4]] = 0
    z = Last.acquire(c.a, w, y, lambda i, j, t: raw[i, j, t - 1])
    good, j, level, values, _, mask = slate(z)
    scores = c.a["prior"] + 1.5 * norm(raw[:, :, 3])
    win = np.argmax(scores, 1)
    assert (mask.sum(1) == 1).all()
    r, k = np.nonzero(mask)
    np.testing.assert_array_equal(j[r, k], win)
    assert (level[r, k] == 4).all()
    chosen, prob, _ = estimates(z, models, models, center)
    for key, p in chosen.items():
        if not key.startswith("raw_"):
            assert (p == k).all()
    np.testing.assert_allclose(prob["field16"][r, k], 1.0)


def test_errors():
    scores = np.zeros((1, 2, 16))
    probs = np.zeros((*scores.shape, 3))
    ok = np.ones((1, 2), bool)
    with pytest.raises(ValueError):
        solve(scores, probs, ok)
    probs[:, :, 0, 0] = 1.0
    with pytest.raises(ValueError):
        solve(scores, probs, ~ok)
    for n in BINS:
        a, p = coarsen(scores, probs, n)
        actual = solve(a, p, ok)
        assert actual[0, 0, 0] == 1
    scores[:, :, 2] = -1
    with pytest.raises(ValueError):
        solve(scores, probs, ok)
