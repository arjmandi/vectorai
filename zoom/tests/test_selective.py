import json
from pathlib import Path

import numpy as np
import pytest

from src.selective import ACTIONS, policy, prepare, proposed, targets, vectorized, verify

RULES = json.loads((Path(__file__).resolve().parents[1] / "output/bounded.json").read_bytes())


@pytest.mark.parametrize("seed", range(64))
def test_probes(seed):
    rng = np.random.default_rng(seed)
    q = 1 + seed
    prior = np.round(rng.normal(size=(q, 8)) * 5, seed % 4)
    if seed % 8 == 0:
        prior[:] = 0
    _, b = proposed(prior)
    z = np.round(rng.normal(size=(q, 8, 2)) * 5 + np.array([10.0, 0.0]), seed % 3)
    if seed % 12 == 0:
        z[:] = 0
    locations, reads = vectorized(b, z, RULES)
    assert np.all(locations[:, 1:] < reads[:, 1:])
    ii = np.arange(q)
    for k in range(len(ACTIONS) + 1):
        a = rng.integers(len(ACTIONS), size=q) if k == len(ACTIONS) else np.full(q, k)
        count = np.zeros(q, int)

        def probe(row, col, a=a, count=count):
            assert (count[row] == col).all()
            assert np.all(col < reads[row, a[row]])
            count[row] += 1
            return z[row, col]

        loc, n = verify(b, a, RULES, probe)
        np.testing.assert_array_equal(loc, locations[ii, a])
        np.testing.assert_array_equal(n, reads[ii, a])
        np.testing.assert_array_equal(n, count)


@pytest.mark.parametrize("k,gain", [(0, 2.0), (1, 0.0), (1, 2.0), (2, 1.0), (4, 0.0), (8, 2.0)])
def test_inputs(k, gain):
    rng = np.random.default_rng(42)
    n = 25
    z = rng.normal(size=(n, 8, 10))
    head = rng.normal(size=(n, 8, 6)) if gain else None
    prior = rng.normal(size=(n, 8))
    token = rng.integers(32, 384, size=(n, 8))
    q = rng.integers(5, 20, size=n)
    cfg = dict(k=k, gain=gain, kind="joint", weight=0.75)
    got = prepare(prior, head, token, q, cfg, z[:, :k] if k else None)
    a, b, w, c, x = got
    assert a.shape == b.shape == (n, 8) and np.all(w < max(8, k)) and c.shape == (n,)
    assert x.shape[0] == n and np.isfinite(x).all()
    for i in range(3):
        part = prepare(
            prior[i : i + 1],
            None if head is None else head[i : i + 1],
            token[i : i + 1],
            q[i : i + 1],
            cfg,
            z[i : i + 1, :k] if k else None,
        )
        for ref, y in zip(got, part, strict=True):
            np.testing.assert_allclose(ref[i], y[0])
    if k < 8:
        with pytest.raises(ValueError):
            prepare(prior, head, token, q, cfg, z)


@pytest.mark.parametrize(
    "allowed", ["adaptive", "direct", "certificate", "static", "one", "one_rule"]
)
def test_decision(allowed):
    rng = np.random.default_rng(34)
    n = 70
    dimension = len(ACTIONS)
    merit = rng.random((n, dimension, 4))
    cost = rng.random((n, dimension)) + 1
    predicted = targets(merit, cost)
    tok = rng.integers(5, 383, (n, 8))
    order = policy(predicted, tok, 0.0, allowed)
    high = policy(predicted, tok, 100.0, allowed)
    assert not high.any()
    if allowed == "adaptive":
        np.testing.assert_array_equal(order, (merit[:, :, 1] + 0.5 * merit[:, :, 2]).argmax(1))
    with pytest.raises(ValueError):
        policy(predicted, tok, -1.0, allowed)
