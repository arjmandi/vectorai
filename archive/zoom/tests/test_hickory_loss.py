from types import SimpleNamespace

import numpy as np
import pytest

from experiments.hickory_check import Enumeration
from experiments.hickory_design import support
from experiments.hickory_select import batch, choose, grid, policies
from src.edit_graph import Paths
from src.hickory_loss import (
    DISTRIBUTIONS,
    LOSSES,
    ROUNDS,
    SCALE,
    Chain,
    features,
    fit,
    stack,
    weights,
)


def item(seed, n=5):
    rng = np.random.default_rng(seed)
    links = support(3, n, seed + 7)
    a, b = links
    a[0, :] = False
    a[1, 2] = True
    b[2, 1] = True
    a[:, 0] = False
    b[:, -1] = False
    a = np.vstack((a, a[1:2]))
    b = np.hstack((b, b[:, 1:3]))
    paths = Paths(a, b)
    return SimpleNamespace(
        paths=paths, states=[SimpleNamespace(x=rng.normal(size=(k, 234))) for k in paths.size]
    )


@pytest.mark.parametrize("kind", DISTRIBUTIONS)
@pytest.mark.parametrize("loss", LOSSES)
@pytest.mark.parametrize("seed", range(3))
def test_exact_batch_gradient(kind, loss, seed):
    rows = [item(seed + i, 4 + i) for i in range(3)]
    laws = [weights(r, kind) for r in rows]
    rng = np.random.default_rng(seed)
    residuals = [[rng.normal(size=n) for n in r.paths.size] for r in rows]
    examples = []
    for row, law, err in zip(rows, laws, residuals, strict=True):
        helper = Enumeration((row.paths.left, row.paths.right))
        p = helper.probability(law)
        scores = np.concatenate(err)
        x = helper.z
        if loss == "joint":
            vals = x @ scores
            grad = x.T @ (p * (vals - p @ vals))
        else:
            pieces = []
            for g, d in zip(np.split(x, np.cumsum(row.paths.size)[:-1], axis=1), err, strict=True):
                value = g @ d
                if loss == "independent":
                    value -= p @ value
                pieces.append(g.T @ (p * value))
            grad = np.concatenate(pieces)
        examples.append(np.split(grad, np.cumsum(row.paths.size)[:-1]))
    expected = stack(examples)
    chain = Chain.from_laws(laws)
    flat = stack(residuals)
    actual = chain.gradient(flat, loss)
    np.testing.assert_allclose(actual, expected, rtol=1.0e-10, atol=1.0e-10)
    a, h = chain.objective(loss)(flat, SimpleNamespace(get_label=lambda: np.zeros_like(flat)))
    np.testing.assert_allclose(a, SCALE * actual, atol=2.0e-6, rtol=2.0e-6)
    assert (h >= 0).all() and (h == 0).any()
    assert flat @ (flat * h) >= flat @ a - 1.0e-6


def test_independent_and_joint_share_marginals():
    chain = Chain.from_laws([weights(item(i), "uniform") for i in range(2)])
    x = np.arange(sum(chain.size)) * 0.1
    assert not np.allclose(chain.gradient(x, "independent"), chain.gradient(x, "joint"))
    for name in ("independent", "joint"):
        g = chain.cut(chain.gradient(x, name))
        for v, ids in zip(g, chain.ids, strict=True):
            np.testing.assert_allclose(np.bincount(ids, v), 0.0, atol=1.0e-12)


@pytest.mark.parametrize("law", DISTRIBUTIONS)
def test_no_answer_leakage(law):
    row = item(248)
    f = stack([features(row)])
    p = weights(row, law)
    row.target = ["words", "other", "hidden"]
    np.testing.assert_array_equal(f, stack([features(row)]))
    for a, b in zip(p.pair, weights(row, law).pair, strict=True):
        np.testing.assert_array_equal(a, b)
    assert np.isfinite(f).all() and f.shape == (sum(row.paths.size), 445)


def test_controlled_grid():
    specs = list(grid())
    assert len(specs) == len({tuple(g.items()) for g in specs}) == 945
    assert len([r for r in specs if r["loss"] == "joint" and r["law"] == "design"]) == 105
    keys = policies(specs, np.arange(len(specs)))
    assert keys["primary"]["law"] == "design" and keys["primary"]["loss"] == "joint"
    assert keys["unrestricted"]["law"] == "tilted"
    assert keys["same_uniform"] == dict(keys["primary"], law="uniform")
    assert keys["same_regression"] == dict(keys["primary"], loss="regression")
    assert keys["pure"]["other"] == ""
    assert keys["primary_free"] == keys["primary"]
    for row in keys.values():
        assert row in specs
    assert policies(specs, [0.0] * 945)["primary"]["rounds"] == ROUNDS[0]


def test_prediction_order():
    class Reader:
        def predict(self, x, num_iteration, **_):
            return x[:, 0] + num_iteration / 10.0

    rows = [item(i, i + 4) for i in range(4)]
    key = ("design", "joint", 96)
    result, _ = batch(rows, {key[:2]: Reader()}, [key])
    for r, bank in zip(rows, result, strict=True):
        for state, y in zip(r.states, bank[key], strict=True):
            np.testing.assert_allclose(state.x[:, 0] + 9.6, y, rtol=1.0e-6)
        c = choose(r.paths, bank, dict(law="design", loss="joint", rounds=96, weight=0, other=""))
        assert c == r.paths.best([s.x[:, 0] for s in r.states])


@pytest.mark.parametrize("loss", LOSSES)
def test_training_reduces_error(loss):
    pytest.importorskip("lightgbm")
    rows = [item(i, 6) for i in range(45)]
    x = stack([features(r) for r in rows])
    y = (x[:, 0] > 0).astype("f")
    chain = Chain.from_laws([weights(r, "uniform") for r in rows])
    model = fit(x, y, chain, loss, 5, 1)
    err = y - model.predict(x, num_threads=1)
    assert err @ chain.gradient(err, loss) < y @ chain.gradient(y, loss)


def test_validation():
    row = item(56)
    c = Chain.from_laws([weights(row, "uniform")])
    with pytest.raises(ValueError):
        c.gradient(np.zeros(sum(c.size)), "unrecognized")
    with pytest.raises(ValueError):
        c.gradient(np.zeros(4), "joint")
    with pytest.raises(ValueError):
        c.objective("bad")
    with pytest.raises(ValueError):
        weights(row, "bad")
    with pytest.raises(ValueError):
        Chain.from_laws([])
    with pytest.raises(ValueError):
        policies([], [])
    row.states[2].x[:, 0] = np.inf
    with pytest.raises(ValueError):
        features(row)
