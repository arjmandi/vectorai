from itertools import permutations, product

import numpy as np
from scipy.special import logsumexp

from src.edelweiss import integer, solve
from src.hibiscus import Contrast, fit, objective


def test_exact_assignment_probability_and_nonseparation_bound():
    rng = np.random.default_rng(550233)
    for n in range(1, 5):
        for y in product(range(3), repeat=n):
            t = Contrast.make(y, [0] * n)
            z = rng.integers(-4, 5, (n, 3)).astype("d") / 4
            idx = np.arange(n)
            r = z[idx, y].sum()
            all_choices = list(product(range(3), repeat=n))
            perm = set(permutations(y))
            loss, g = t.permutations(z)
            score = np.asarray([z[idx, q].sum() - r for q in all_choices])
            keep = [q in perm for q in all_choices]
            assert np.isclose(loss[0], logsumexp(score[keep]))
            a, b = t.ordinary(np.asfortranarray(z))
            assert np.isclose(a.sum(), logsumexp(score))
            assert a.sum() >= loss[0] - 1e-12
            assert np.allclose(g.sum(0), 0) and np.allclose(g.sum(1), 0)
            assert np.allclose(b.sum(1), 0)
            mask = [sum(p != q for p, q in zip(k, y, strict=True)) <= 1 for k in all_choices]
            assert np.isclose(t.one_error(z)[0][0], logsumexp(score[mask]))
            if not solve(integer(z)[0], y).feasible():
                assert loss[0] >= np.log(2) - 1e-12
            if len(perm) == 1:
                assert loss[0] == 0 and (g == 0).all()


def test_feature_gradient_with_missing_groups_and_shifts():
    rng = np.random.default_rng(5819)
    y = np.array([1, 0, 1, 1, 2, 1, 0, 0, 2])
    ids = np.array([4, 3, 7, 9, 7, 7, 3, 4, 7])
    t = Contrast.make(y, ids)
    z = rng.normal(size=(len(y), 3))
    x = np.column_stack([rng.normal(size=(len(y), 5)), np.ones(len(y))])
    old, g = t.permutations(z)
    new, h = t.permutations(z + rng.normal(size=(10, 3))[ids] + rng.normal(size=(len(y), 1)))
    assert np.allclose(old, new) and np.allclose(g, h)
    for kind, weight in (("conditional", 0), ("row", 0), ("single", 0), ("row", 2)):
        flags = kind != "conditional"
        a = x if flags else x[:, :-1]
        q = rng.normal(size=a.shape[1] * 3)
        args = (a, z, t, kind, weight, 0.1, flags)
        _, g = objective(q, *args)
        h = 2e-6
        for v in np.eye(len(q)):
            assert np.isclose(
                (objective(q + v * h, *args)[0] - objective(q - v * h, *args)[0]) / (2 * h),
                g @ v,
                rtol=3e-6,
                atol=2e-9,
            )
        b, r = fit(*args)
        assert np.isfinite(b).all() and r["residual"] < 1e-5


def test_extreme_scores_stay_finite():
    t = Contrast.make([0, 2, 2, 1], [0, 1, 0, 1])
    z = np.tile([0.0, -2e5, 1e4], (4, 1))
    for f in (t.ordinary, t.one_error, t.permutations):
        a, b = f(z)
        assert np.isfinite(a).all() and np.isfinite(b).all()
