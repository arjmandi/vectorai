from dataclasses import replace
from itertools import product
from math import lcm

import numpy as np
import pytest

from src.dice import TOTAL, S, exact, kernel, kernels, numerator, pivots, slow, verify_decision
from src.native import extension


def literal(w, model):
    n, k = w.shape
    a = model.right @ model.left.T if model.mode != "dense" else model.right
    z = []
    for m in range(1, min(n, k) + 1):
        for i in range(n - m + 1):
            t = sum(
                int(w[j, d]) * int(a[m - 1, d]) * max(0, min(i + m, j + d + 1) - max(i, j))
                for j in range(n)
                for d in range(k)
            )
            z.append((t, -m, -i))
    z.sort(reverse=True)
    s, m, i = z[0]
    ok = all(s * int(model.ratio[-r - 1, 0]) > t * int(model.ratio[-m - 1, 1]) for t, r, j in z[1:])
    return -i, -i - m, int(ok), s


@pytest.mark.parametrize("seed", range(19))
def test_exhaustive_intervals(seed):
    rng = np.random.default_rng(seed)
    n, k = rng.integers(1, 11, 2).tolist()
    p = np.array([0, n])
    w = rng.integers(0, 100, size=(n, k), dtype=np.int32)
    w[np.arange(n)[:, None] + np.arange(k) >= n] = 0
    w[0, 0] += 1
    ref, den = exact(w, p)
    x = slow(w)
    assert (*ref[0, :3], numerator(ref[0])) == x
    assert den == lcm(*range(1, 2 * k + 1))
    for model in kernels(k, range(1, k + 1)).values():
        v = verify_decision(model.replay(w, p), p)[0]
        assert tuple(v[:4]) == literal(w, model)
        if v[2]:
            assert tuple(v[:2]) == x[:2] and x[2] == 1


@pytest.mark.parametrize("k", [1, 2, 3, 7, 30, 31, 128, 512])
def test_error_equation(k):
    u = np.arange(1, k + 1)
    target = 2 / (u[:, None] + u)
    for h in range(1, min(k, 12) + 1):
        a, b, j = pivots(k, h)
        assert len(set(j)) == h
        np.testing.assert_allclose(target - a @ a.T, target * (b[:, None] * b), atol=1e-14)
        for t in ("linear", "adi"):
            q = kernel(t, k, h)
            z = (q.left @ q.right.T).T
            assert np.all(q.ratio[:, 0, None] <= (u[:, None] + u) * z)
            assert np.all(q.ratio[:, 1, None] >= (u[:, None] + u) * z)
            assert q.ratio.max() <= 4 * S * S


def test_all_binary_posteriors_and_ties():
    n = 3
    vals = []
    centers = np.triu_indices(n)
    for b in product((0, 1), repeat=6):
        if not any(b):
            continue
        a = np.zeros((n, n), np.int32)
        a[centers[0], centers[1] - centers[0]] = b
        vals.append(a)
    w = np.vstack(vals)
    p = np.arange(0, len(w) + 1, n)
    ref, _ = exact(w, p)
    assert (ref[:, 2] > 1).any()
    assert [(*row[:3], numerator(row)) for row in ref] == [slow(a) for a in vals]
    for m in kernels(3, (1, 2, 3)).values():
        v = verify_decision(m.replay(w, p), p)
        same = (v[:, :2] == ref[:, :2]).all(1) & (ref[:, 2] == 1)
        assert np.all((v[:, 2] == 0) | same)


@pytest.mark.parametrize("k", [1, 7, 30, 512])
def test_maximum_mass(k):
    w = np.zeros((k, k), dtype=np.int32)
    w[0, -1] = TOTAL
    p = np.array([0, k])
    for m in kernels(k, range(1, min(k, 6) + 1)).values():
        z = verify_decision(m.replay(w, p), p)[0]
        if z[2]:
            assert tuple(z[:2]) == (0, k)
    if k <= 30:
        ref, den = exact(w, p)
        assert numerator(ref[0]) == TOTAL * den


def test_reject_forged_bound():
    m = kernel("adi", 30, 3)
    x = m.ratio.copy()
    x[0, 1] -= 1
    with pytest.raises(ValueError):
        replace(m, ratio=x).check()
    w = np.array([[1]], np.int32)
    p = np.array([0, 1])
    v = kernel("dense", 1).replay(w, p)
    v[0, 2] = 0
    with pytest.raises(ValueError):
        verify_decision(v, p)


def test_tickets_and_roundoff():
    x = np.arange(15).reshape(5, 3).astype(float)
    p = np.array([0, 1, 5])
    w, t = extension("dice").tickets(x, p, 3, 1.0)
    assert w[0, 0] == TOTAL and w[0].sum() == TOTAL and w[1:].sum() == TOTAL
    p = np.zeros_like(w, dtype=float)
    for i in range(1, 5):
        for d in range(min(5 - i, 3)):
            p[i, d] = np.exp(x[i, 0] + x[i + d, 1])
    p[1:] /= p.sum()
    assert t[1] == pytest.approx(0.5 * np.abs(p[1:] - w[1:] / TOTAL).sum(), abs=1e-15)


@pytest.mark.parametrize("bad", [0, TOTAL + 1, -1])
def test_invalid_mass(bad):
    with pytest.raises(ValueError):
        exact(np.array([[bad]], "i"), np.array([0, 1]))


def test_malformed_views():
    with pytest.raises(ValueError):
        exact(np.array([[1, 1]], "i"), np.array([0, 1]))
    with pytest.raises(ValueError):
        extension("dice").tickets(np.full((1, 3), np.nan), np.array([0, 1]), 1, 1.0)
    with pytest.raises(ValueError):
        extension("dice").bounds(np.ones((3, 4), int), np.ones((3, 1), int))
    with pytest.raises(ValueError):
        extension("dice").bounds(np.zeros((3, 1), int), np.ones((3, 1), int))
    with pytest.raises(ValueError):
        kernel("dense", 1).replay(np.ones((3, 1), "i"), np.array([0, 3, 2, 3]))
