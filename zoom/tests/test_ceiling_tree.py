from itertools import combinations, product

import numpy as np
import pytest

from src.native import extension

C = extension("ceiling")


def brute(a, b):
    f = [-(10**30)] * (len(a) + 1)
    for k in range(len(f)):
        f[k] = max(
            sum(a[i] for i in seq) + sum(max(b[i], b[j]) for i, j in combinations(seq, 2))
            for seq in combinations(range(len(a)), k)
        )
    return f


def compare(v, w, t, all_subsets):
    a, d, info = C.solve(v, w)
    proof = C.verify(v, w, a, d, t)
    g, h = C.greedy(v, w)
    assert np.array_equal(a, g) and np.array_equal(d, h)
    f = np.cumsum([0, *d])
    assert np.array_equal(f, C.quadratic(v, w))
    if all_subsets:
        assert list(f) == brute(v.tolist(), w.tolist())
    assert info["height"] < 2 * (1 + len(v).bit_length())
    growth = f - np.arange(len(f)) * t
    assert proof["excess"] == growth.max()
    assert proof["best_count"] == np.flatnonzero(growth == growth.max())[-1]
    assert all(
        int(x) * proof["critical_count"] <= proof["critical_sum"] * k
        for k, x in enumerate(f[1:], 1)
    )


@pytest.mark.parametrize("n", range(1, 6))
def test_all(n):
    for z in product(range(3), repeat=n * 2):
        a = np.array(z, np.int64)
        compare(a[:n], a[n:], n, True)


def test_difficult_orders():
    r = np.random.default_rng(9075)
    for n in (1, 2, 3, 7, 8, 11, 21, 34, 101, 1000, 2500):
        for v in (
            np.arange(n),
            np.arange(n)[::-1],
            np.zeros(n),
            r.integers(-300000, 300000, size=n),
        ):
            for w in (np.arange(n), np.zeros(n), r.integers(0, 30, size=n)):
                compare(v.astype(np.int64), w.astype(np.int64), 42, n <= 11)


def test_checker_rejections():
    v, w, p = C.inputs(49)
    ix, d, info = C.solve(v, w)
    for k in range(len(ix)):
        q = d.copy()
        q[k] += 1
        with pytest.raises(ValueError):
            C.verify(v, w, ix, q, p)
        j = ix.copy()
        j[k] = j[(k + 1) % len(ix)]
        with pytest.raises(ValueError):
            C.verify(v, w, j, d, p)
        j = ix.copy()
        j[k], j[(k + 1) % len(ix)] = int(j[(k + 1) % len(ix)]), int(j[k])
        with pytest.raises(ValueError):
            C.verify(v, w, j, d, p)
    z = np.zeros_like(v)
    u = C.solve(z, z)
    with pytest.raises(ValueError):
        C.verify(z, z, u[0][::-1].copy(), z, 0)
    bads = [(v, w[:-1]), (v, -w), (v.reshape(7, 7), w), (v[:0], w[:0])]
    for y, h in bads:
        with pytest.raises(ValueError):
            C.solve(y, h)
    with pytest.raises(TypeError):
        C.solve(v.astype("i"), w)
    for key in (-(2**63), 2**62, -(2**62)):
        v[0] = key
        with pytest.raises(ValueError):
            C.solve(v, w)
    with pytest.raises(ValueError):
        C.inputs(0)


def test_currency():
    mask = (1 << 64) - 1

    def mix(x):
        x = (x + 0x9E3779B97F4A7C15) & mask
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
        return x ^ (x >> 31)

    n = 48
    v, w, p = C.inputs(n)
    assert p == 8 * 2 * n * 64 * 16
    for i in range(n):
        pos = 104729 + i * 17
        d = mix(pos) % 65
        rewards = [mix(pos + j + 1) % 33 for j in range(16)]
        val = sum(
            max(0, (64 + sign * d) * r - 64 * 12)
            for sign, r in zip([-1] * 8 + [1] * 8, rewards, strict=True)
        )
        assert w[i] == 8 * 16 * d and v[i] == 2 * n * val
