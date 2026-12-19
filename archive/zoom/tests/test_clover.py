from dataclasses import replace

import numpy as np
import pytest

from src.clover import Observations, assignment, bundle, raw
from src.clover_features import Design, blocks, designs
from src.clover_fit import Targets, fit, gram, infer, linear, predict, standardize
from src.lilac import ANSWERS


def labels():
    return [
        dict(
            PassageID=j // 2,
            QuestionID=j,
            PassageEditID=k,
            sentence2=str(j),
            label="maybe" if j == 0 and k == 2 else ANSWERS[(j + k) % 3],
        )
        for j in range(4)
        for k in range(4)
    ]


def fake(model):
    rng = np.random.default_rng(116905)
    addr = np.arange(64).reshape(-1, 4)
    words = np.broadcast_to([0, 24, 95, 113], addr.shape)

    def arr(*size):
        return rng.standard_normal((64, *size)).astype("f")

    if model == "daisy":
        return Observations(model, addr, words, arr(36, 3)).verify()
    logp = arr(7, 3, 2)
    logp[:, 4:, 2] = np.nan
    return Observations(
        model, addr, words, logp, arr(7, 8, 5, 3), arr(7, 512).astype("f2")
    ).verify()


def test_difference_loss_is_the_pairwise_dirichlet_form():
    y = Targets.make(labels())
    n = len(y.label)
    assert n == 45 and len(set(y.group)) == 12
    x = np.random.default_rng(8149).normal(size=(n, 9))
    np.testing.assert_allclose(gram(x), x.T @ x, atol=1e-12)
    z = y.means(x)
    pair = np.zeros((9, 9))
    for k in set(y.group):
        use = np.flatnonzero(y.group == k)
        for i in use:
            for j in use:
                if i < j:
                    pair += np.outer(x[i] - x[j], x[i] - x[j]) / len(use)
    np.testing.assert_allclose(gram(x) - gram(z), pair, atol=1e-11)


def test_graph_coefficients_equal_full_stacked_least_squares():
    y = Targets.make(labels())
    rng = np.random.default_rng(3174)
    x = rng.standard_normal((48, 10))
    rawdata = [x[:, :3], x[:, 3:], np.ones((len(x), 1))]
    a, mu, w = standardize(rawdata, y)
    assert a.shape == (45, 11)
    assert np.allclose((np.column_stack(rawdata)[y.use] - mu) * w, a)
    d = Design("daisy", "letter", "final", False, "ridge")
    ps = tuple(d.policies())
    model = linear(rawdata, y, ps)
    output = infer(rawdata, model, d)[y.use]
    same = y.group[:, None] == y.group[None, :]
    h = np.eye(len(a)) - same / same.sum(1, keepdims=True)
    b = np.eye(3)[y.label]
    for j, f in enumerate(ps):
        v = np.c_[a, np.ones(len(a))]
        rows = np.vstack(
            (
                v,
                np.sqrt(f.graph) * (h @ v),
                np.sqrt(f.setting / 100 * len(a)) * np.eye(v.shape[1])[:-1],
            )
        )
        goals = np.vstack((b, np.sqrt(f.graph) * (h @ b), np.zeros((v.shape[1] - 1, 3))))
        expected = np.linalg.lstsq(rows, goals, rcond=None)[0]
        np.testing.assert_allclose(v @ expected, output[:, j], rtol=1e-10, atol=1e-10)


def test_assignment_equals_explicit_hypotheses():
    x = np.random.default_rng(26879).normal(size=(137, 3, 2))
    guess = assignment(x)
    full = np.column_stack([sum(x[:, j, int(i != j)] for j in range(3)) for i in range(3)])
    np.testing.assert_allclose(guess - guess[:, :1], full - full[:, :1], atol=1e-12)
    np.testing.assert_array_equal(guess.argmax(-1), full.argmax(-1))


@pytest.mark.parametrize("model", ["bluebell", "daisy"])
def test_features_are_independent_by_input(model):
    data = fake(model)
    changed = replace(data, values=-data.values)
    changed.values[:4] = data.values[:4]
    names = []
    for (p, a), (q, b) in zip(raw(data), raw(changed), strict=True):
        assert p == q and np.array_equal(a[0], b[0])
        names.append(p.name)
    for d in designs(model):
        for v, w in zip(blocks(data, d), blocks(changed, d), strict=True):
            assert len(v) == 64 and np.isfinite(v).all()
            assert np.array_equal(v[:4], w[:4])
        names.extend(p.name for p in d.policies())
    assert len(names) == len(set(names))
    bad = data.lookup.copy()
    bad[1, 2] = bad[0, 2]
    with pytest.raises(ValueError):
        replace(data, lookup=bad).verify()


def test_physical_bundle_and_selector():
    old = fake("bluebell")
    parts = []
    for i in (0, 8):
        s = slice(4 * i, 4 * (i + 8))
        parts.append(
            dict(
                logp=old.values[s],
                lookup=old.lookup[i : i + 8] - 4 * i,
                words=old.words[i : i + 8],
                internal=old.internal[s],
                features=old.features[s],
            )
        )
    d = bundle("bluebell", parts)
    np.testing.assert_array_equal(d.values, old.values)
    np.testing.assert_array_equal(d.lookup, old.lookup)
    s = Design("bluebell", "assign", "score", True, "ridge")
    model = fit(d, s, Targets.make(labels()))
    result = list(predict(d, s, model))
    assert len(result) == 6 and all(q.shape == (16, 4) for _, q in result)


def test_gradient_boosted_fit():
    try:
        pytest.importorskip("lightgbm")
    except OSError as exc:
        if "libomp" not in str(exc):
            raise
        pytest.skip("Optional LightGBM runtime is missing libomp")
    d = fake("daisy")
    s = Design("daisy", "letter", "final", True, "boost")
    model = fit(d, s, Targets.make(labels()))
    result = list(predict(d, s, model))
    assert len(result) == 2 and all(q.shape == (16, 4) for _, q in result)
