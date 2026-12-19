from itertools import combinations

import numpy as np
import pytest

from src.rays_data import PROBES
from src.rays_score import (
    Evaluate,
    Observed,
    compare,
    contrast,
    decision,
    effects,
    metrics,
    resample,
    trajectory,
)
from src.tangent import Memory, response


def toy(n=77, scale=1.0):
    rng = np.random.default_rng(39)
    return (
        rng.normal(size=(11, 3)) * scale,
        Memory(rng.normal(size=(n, 3)), np.zeros(n), rng.normal(size=(n, 7))).cast(),
    )


@pytest.mark.parametrize("scale", [0.001, 1, 7, 90, 1000])
@pytest.mark.parametrize("block", [1, 6, 32])
def test_multiscale_path_by_independent_exponentials(scale, block):
    q, m = toy(scale=scale)
    full = trajectory(q, m, block)
    assert tuple(full) == PROBES
    for t, out in full.items():
        expected = response(t * q, m)
        np.testing.assert_allclose(out.y, expected.y, atol=2e-12, rtol=3e-11)
        np.testing.assert_allclose(out.z, expected.z, rtol=1e-12, atol=2e-12)


@pytest.mark.parametrize("dtype", ["e", "f", "d"])
def test_grouped_computation(dtype):
    q, m = toy()
    n = m.cast(dtype)
    data = {"a": m, "b": n, "c": Memory(n.k, n.b, 2 * n.v), "d": m}
    out = Evaluate(data).read(q)
    for i, model in enumerate(data.values()):
        target = response(q, model)
        np.testing.assert_allclose(target.y, out.y[i], atol=1e-13)
        np.testing.assert_allclose(target.z, out.z[i], atol=1e-13)


@pytest.mark.parametrize("n", [2, 3, 4, 8])
def test_contrast_against_all_pairs(n):
    rng = np.random.default_rng(22)
    y = rng.normal(size=(n, 3, 31, 2))
    z = rng.uniform(size=(n, 3, 31))
    goal = Observed(y[:, 0], z[:, 0])
    estimate = Observed(y, z)
    rows = effects(goal, estimate)
    exact = np.sum(
        [((y[i] - y[j]) ** 2).sum(axis=-1) for i, j in combinations(range(n), 2)], axis=0
    )
    np.testing.assert_allclose(exact, contrast(y))
    for k in range(3):
        data = metrics(rows[k].sum(0))
        assert data["relative"] == pytest.approx(
            np.linalg.norm(y[:, 0] - y[:, k]) / np.linalg.norm(y[:, 0])
        )
        diff = y[:, k] - y[:, 0]
        numerator = sum(np.sum((diff[i] - diff[j]) ** 2) for i, j in combinations(range(n), 2))
        assert data["paired"] == pytest.approx(np.sqrt(numerator / exact[0].sum()))
    draw = resample(np.arange(31) % 4, 100)
    interval = compare(rows[0], rows[1], draw)
    assert len(interval) == 2 and max(r["upper"] for r in interval) < 0
    with pytest.raises(ValueError):
        compare(rows[0], rows[1] * 2, draw)


def test_paired_request_counts():
    owner = np.array([0, 2, 2, 0, 1, 0, 2, 0, 0])
    draw = resample(owner, 1000)
    for i in np.unique(owner):
        np.testing.assert_array_equal(draw[:, owner == i].sum(1), np.sum(owner == i))
    assert np.all(draw[:, 4] == 1)
    np.testing.assert_array_equal(draw, resample(owner, 1000))


def test_owner_decisions_preserve_stable_ties():
    score = np.array([[1, 1, 0], [1, 1, 2], [0, 2, 3], [2, 1, 0.0]])
    owner = np.array([0, 2, 1, 2])
    s = decision(score, owner, teacher=np.zeros(4))
    assert s["correct"] == s["agreement"] == 2
    assert s["ties"] == 1 and s["top2"] == 3
    with pytest.raises(ValueError):
        decision(score, owner[:-1])
