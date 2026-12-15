"""Verify the imputation distribution and the compiled evaluator separately."""

import numpy as np
import pytest
from catboost import CatBoostClassifier
from scipy.special import expit

from src.conditional import Imputer, Teacher, fuse, statistics
from src.conditional_tree import Ensemble


def source(seed=2):
    r = np.random.default_rng(seed)
    q, m = 7, 5
    p = r.uniform(size=(q, m, 4))
    return Imputer(p / p.sum(2, keepdims=True), [-5.0, -0.8, 0.5, 7]), r


@pytest.mark.parametrize("kind", ["mean", "median", "1", "2", "4", "16", "64", "256"])
@pytest.mark.parametrize("seed", range(5))
def test_no_hidden_values(kind, seed):
    impute, r = source(seed)
    observed = r.normal(size=impute.shape)
    keep = r.random(impute.shape) < 0.44
    redacted = observed.copy()
    redacted[~keep] = np.nan
    one = np.concatenate(list(impute.complete(observed, keep, kind)))
    other = np.concatenate(list(impute.complete(redacted, keep, kind)))
    np.testing.assert_array_equal(one, other)
    np.testing.assert_allclose(one[:, keep], np.broadcast_to(observed[keep], one[:, keep].shape))
    if kind == "256":
        assert np.max(abs(one.mean(0)[~keep] - impute.mean[~keep])) <= 12 / 256.0 + 1.0e-5
    if kind == "mean":
        np.testing.assert_array_equal(one[0, ~keep], impute.mean[~keep])
    if kind == "median":
        assert np.isin(one[:, ~keep], impute.levels.astype("f")).all()
    assert len(np.concatenate(list(impute.complete(observed, np.ones_like(keep), kind)))) == 1


@pytest.mark.parametrize("seed", range(10))
def test_scenario_measures(seed):
    a = np.random.default_rng(seed).integers(3, size=(4, 8, 7)).astype("f")
    a[0, 0] = 0
    z = statistics(a)
    for (i, j), _ in np.ndenumerate(a[:, :, 0]):
        v = a[i, j]
        mean = v.mean()
        norm = (v - mean) / max(v.std(), 1.0e-6)
        np.testing.assert_array_equal(z[i, j, :, 0], v)
        np.testing.assert_allclose(z[i, j, :, 1], v - v.max())
        np.testing.assert_allclose(z[i, j, :, 2], norm)
        np.testing.assert_array_equal(z[i, j, np.argsort(-v, kind="stable"), 3], np.arange(len(v)))
        np.testing.assert_allclose(z[i, j, :, 4], mean)
        np.testing.assert_allclose(z[i, j, :, 5], norm.max())


def fit(seed, depth):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(380, 12)).astype("f")
    target = (x[:, 1] + np.maximum(x[:, 9], x[:, 11]) + x[:, 7] > 0.1).astype(int)
    return CatBoostClassifier(
        iterations=28,
        depth=depth,
        verbose=False,
        allow_writing_files=False,
        random_seed=seed,
        thread_count=1,
    ).fit(x, target)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("depth", [2, 3, 5, 6, 8])
def test_specialized(seed, depth):
    model = fit(seed, depth)
    tree = Ensemble(model, 6)
    impute, r = source(seed)
    z = r.normal(size=(7, 9, 5)).astype("f")
    t = Teacher(tree, z, 5)
    scores = r.normal(size=(7, 5))
    for paid in (
        np.ones_like(scores, bool),
        r.random(scores.shape) < 0.5,
        np.zeros_like(scores, bool),
    ):
        got = t.predict(impute, scores, paid, "16")
        full = []
        for part in impute.complete(scores, paid, "16"):
            for stats in statistics(part):
                x = np.zeros((*z.shape[:2], 12), "f")
                x[:, :, :5] = z
                x[:, :5, 5] = 1.0
                x[:, :5, 6:] = stats
                a = model.predict_proba(x.reshape(-1, 12), thread_count=1)[:, 1].reshape(
                    z.shape[:2]
                )
                full.append(a)
        np.testing.assert_allclose(got, np.mean(full, 0), rtol=0.0, atol=2.0e-15)
        u = r.normal(size=got.shape)
        np.testing.assert_allclose(expit(fuse(got, u, paid, "all", 1.0)), got)
        np.testing.assert_allclose(expit(fuse(got, u, paid, "all", 0.0)), expit(u))
        f = expit(fuse(got, u, paid, "paid", 0.5))
        money = np.zeros_like(f, bool)
        money[:, :5] = paid
        np.testing.assert_allclose(f[money], 0.5 * (got + expit(u))[money])
        np.testing.assert_allclose(f[~money], expit(u)[~money])
    # At exact comparison boundaries, the open side must match native CatBoost.
    for k, borders in model.get_borders().items():
        if k < 6 or not borders:
            continue
        x = r.normal(size=(len(borders), 12)).astype("f")
        x[:, k] = borders
        f = tree.specialize(x[:, :6])
        ref = model.predict(x, prediction_type="RawFormulaVal", thread_count=1)
        np.testing.assert_allclose(ref, f(x[None, :, 6:])[0], rtol=0.0, atol=1.0e-14)


def test_invalid():
    impute, r = source()
    with pytest.raises(ValueError):
        list(impute.draws("3"))
    with pytest.raises(ValueError):
        Imputer(np.ones((4, 2, 2)), [0.1, 1.0])
    with pytest.raises(ValueError):
        list(impute.complete(np.full(impute.shape, np.nan), np.ones(impute.shape, bool), "4"))
    with pytest.raises(ValueError):
        fuse(np.ones((3, 4)), np.ones((3, 4)), np.ones((3, 2), bool), "mistake", 0.5)
    with pytest.raises(ValueError):
        statistics(r.normal(size=(1, 3)))
    with pytest.raises(ValueError):
        Ensemble(fit(8, 3), 0)
