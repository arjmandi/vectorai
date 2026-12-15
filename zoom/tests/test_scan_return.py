from itertools import product

import numpy as np
import pytest
from scipy.special import softmax

from src.scan_return import Resume, facts, flow


def case(seed, n):
    g = np.random.default_rng(seed)
    q = g.integers(1, 59, n)
    length = g.integers(1, 383, (n, 8))
    prior = -np.sort(g.normal(size=(n, 8)) * 3, axis=1)
    head = g.normal(size=(n, 8, 6))
    head[:, :, 0] = 0
    head[:, :, 1] = 1
    model = {"coef": g.normal(size=19)}
    for start in range(1, 4):
        for kind in ("rich", "local"):
            x = facts(prior, length, head, start, kind == "rich")
            model[f"{kind}_{start}"] = g.normal(size=x.shape[2])
    return prior, length, q, head, model


@pytest.mark.parametrize("seed", range(19))
@pytest.mark.parametrize("start", [1, 2, 3])
def test_hidden(seed, start):
    p, d, q, h, m = case(seed, 9)
    old = h.copy()
    h[:, start:] = np.nan
    for kind in ("local", "rich", "gap", "peak", "uniform", "prior"):
        item = Resume(start, kind, start + 1.5)
        np.testing.assert_array_equal(item.get(p, d, q, h, m), item.get(p, d, q, old, m))
        result = item.get(p, d, q, h, m)
        assert np.all((result >= start) & (result <= 8))
        assert result.sum() <= len(p) * (start + 1.5)
        if kind in ("gap", "peak", "uniform"):
            assert result.sum() == int(len(p) * (start + 1.5))
    # A pure likelihood-ratio update on visible locations preserves odds among hidden candidates.
    a = Resume(start, "prior", 4).predictions(p, d, q, h, m)
    b = Resume(start, "local", 4).predictions(p, d, q, h, m)
    ratio = b[:, start:] / a[:, start:]
    np.testing.assert_allclose(ratio, np.repeat(ratio[:, :1], 9 - start, axis=1), rtol=1.0e-10)
    h[:, 0] = np.nan
    with pytest.raises(ValueError):
        facts(p, d, h, start, True)


@pytest.mark.parametrize("seed", range(28))
@pytest.mark.parametrize("resource", ["locations", "tokens"])
def test_optimum(seed, resource):
    start = 1 + seed % 3
    rule = Resume(start, "rich", start + 1.5, resource, 2 ** (seed % 4))
    p, d, q, h, m = case(seed, 3)
    pred = rule.predictions(p, d, q, h, m)
    count = rule.allocate(d, pred)
    prefix = np.cumsum(d if resource == "tokens" else np.ones_like(d), 1)
    cap = int((rule.amount - start) * 3 * (160 if resource == "tokens" else 1))
    row = np.arange(3)
    cost = prefix - prefix[:, start - 1 : start]
    value = np.cumsum(pred[:, :8] * np.where(np.arange(8) >= 3, rule.late, 1), axis=1)
    v = np.rint((value - value[:, start - 1 : start]) * 2**20)
    other = max(
        v[row, j].sum() for j in product(range(start - 1, 8), repeat=3) if cost[row, j].sum() <= cap
    )
    assert cost[row, count - 1].sum() <= cap
    assert v[row, count - 1].sum() == other


@pytest.mark.parametrize("seed", range(17))
def test_flow(seed):
    g = np.random.default_rng(seed)
    p = g.normal(0, 5, (38, 9))
    u = g.normal(0, 3, p.shape)
    exact = flow(p, u)
    np.testing.assert_allclose(exact, softmax(p + u, axis=1))
    np.testing.assert_allclose(flow(p, u + 100), exact, atol=2.0e-14)
    np.testing.assert_allclose(flow(p, u, 2**30), exact, atol=1.0e-7)
    for k in (1, 2, 4, 16):
        target = softmax(p, axis=1) * np.maximum(0.0, 1 + (u - u.max(1, keepdims=True)) / k) ** k
        target /= target.sum(1, keepdims=True)
        np.testing.assert_allclose(flow(p, u, k), target, atol=1.0e-13)


def test_invalid():
    for spec in (
        (0, "prior", 2),
        (1, "other", 2),
        (3, "rich", 2),
        (2, "gap", 4, "tokens"),
        (1, "local", 5, "locations", 7),
        (1, "rich", 3, "locations", 1, -1),
    ):
        with pytest.raises(ValueError):
            Resume(*spec)
    with pytest.raises(ValueError):
        flow(np.ones((4, 9)), np.ones((4, 2)))
