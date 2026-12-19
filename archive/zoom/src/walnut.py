"""Exact finite-dimensional checks on uncertain word counts, including repetitions."""

from itertools import combinations_with_replacement
from math import comb, isqrt, lcm

import numpy as np

from .rowan import check


def hypotheses(v, k):
    check(v > 0 and k > 0)
    return comb(v + k, k) - 1


def dimension(v, k):
    check(v > 0 and k > 0)
    if v == 1:
        return k
    if v == 2:
        return k * (k + 3) // 2
    return v * k * (k + 1) // 2


def entries(v, k, h):
    check(v > 0 and k > 0 and h >= 0)
    return sum(comb(v, j) * comb(b, j) for b in range(1, k + 1) for j in range(min(h, v, b) + 1))


def bags(v, k):
    check(0 < hypotheses(v, k) <= 10000)
    out = []
    for b in range(1, k + 1):
        for row in combinations_with_replacement(range(v), b):
            out.append(np.bincount(row, minlength=v))
    return np.array(out, dtype=np.int64)


def incidence(bag):
    n = np.asarray(bag)
    check(
        n.ndim == 2
        and n.dtype.kind in "iu"
        and n.min() >= 0
        and 1 <= n.sum(1).min()
        and n.sum(1).max() <= 384
    )
    return (n[:, :, None] > np.arange(n.sum(1).max())).astype(np.int64)


def encode(bag, mass):
    check(
        mass.shape == (len(bag),) and mass.min() >= 0 and np.isfinite(mass).all() and mass.sum() > 0
    )
    z = incidence(bag)
    count = bag.sum(1)
    return np.stack(
        [np.einsum("i,ijk->jk", mass * (count == b), z) for b in range(1, z.shape[-1] + 1)]
    )


def flow(code, query, t=None):
    """Truncated decimal-time dynamics, or its infinite-time analytic limit."""
    y = np.asarray(query)
    k, v, k2 = code.shape
    check(
        y.shape == (v,)
        and y.dtype.kind in "iu"
        and y.min() >= 0
        and y.sum() > 0
        and k == k2
        and (code >= 0).all()
    )
    q = y[:, None] > np.arange(k)
    total = (code * q).sum((1, 2))
    rate = y.sum() + np.arange(1, k + 1)
    if t is not None:
        check(np.isfinite(t) and t >= 0)
        return float(2 * (total * (-np.expm1(-rate * t)) / rate).sum())
    return float(2 * (total / rate).sum())


def prime(p):
    return p >= 2 and all(p % q for q in range(2, isqrt(p) + 1))


def rank_mod(x, p):
    """A rank lower bound over the rationals. Never use as an upper bound."""
    z = np.asarray(x)
    check(z.ndim == 2 and z.dtype.kind in "iu" and 2 <= p < 2**30 and prime(p))
    a = z.astype(np.int64) % p
    r = 0
    for j in range(a.shape[1]):
        choices = np.flatnonzero(a[r:, j])
        if not len(choices):
            continue
        i = r + choices[0]
        if i != r:
            a[[i, r]] = a[[r, i]]
        a[r, j:] = a[r, j:] * pow(int(a[r, j]), -1, p) % p
        ix = np.flatnonzero(a[r + 1 :, j]) + r + 1
        a[ix, j:] = (a[ix, j:] - a[ix, j, None] * a[r, j:]) % p
        r += 1
        if r == len(a):
            break
    return r


def matrices(bag):
    check(int(np.max(bag.sum(1))) <= 8)
    z = incidence(bag).reshape(len(bag), -1)
    k = int(bag.sum(1).max())
    denom = lcm(*range(1, 2 * k + 1))
    w = bag.sum(1)
    sizes = w[:, None] + w[None]
    count = z @ z.T
    check(np.array_equal(count, np.minimum(bag[:, None], bag[None]).sum(2)))
    f = count * 2 * (denom // sizes)
    j = count * (denom // (sizes - count))
    check((f.diagonal() == denom).all() and (j.diagonal() == denom).all())
    return denom, f, j


def verify_small(v, k, seed, prime_list=(1000003, 1000033, 1000037)):
    n = hypotheses(v, k)
    check(n <= 400 and v <= 6 and k <= 6)
    y = bags(v, k)
    check(len(y) == n)
    denom, f, j = matrices(y)
    r = dimension(v, k)
    ranks = [0] * 4
    used = 0
    for p in prime_list:
        used += 1
        check((100 * denom) % p != 0)
        for i, m in enumerate((f, f[:, 1:] - f[:, 0, None], j, 99 * f + j)):
            ranks[i] = max(ranks[i], rank_mod(m, p))
        if ranks == [r, r - 1, n, n]:
            break
    check(ranks == [r, r - 1, n, n])
    rng = np.random.default_rng(seed)
    q = incidence(y)
    lengths = y.sum(1)
    den = denom // (lengths[:, None] + np.arange(1, k + 1))
    errors = []
    for trial in range(3):
        mass = rng.integers(1, 100, n, dtype=np.int64)
        code = encode(y, mass)
        pred = 2 * np.einsum("nb,bvj,nvj->n", den, code, q)
        truth = f @ mass
        check(np.array_equal(pred, truth))
        if trial == 0:
            s = code / mass.sum()
            for a, x in zip(y, truth / (denom * mass.sum()), strict=True):
                value = flow(s, a)
                errors.append(abs(value - x))
                for t in (0.0, 0.01, 0.5, 2.0, 5.0, 10.0):
                    z = flow(s, a, t)
                    check(
                        z <= value + 1e-14
                        and value - z <= np.exp(-(a.sum() + 1) * t) * value + 1e-14
                    )
    check(max(errors) < 1.0e-13)
    return dict(
        words=v,
        maximum=k,
        hypotheses=n,
        expected=r,
        f1=ranks[0],
        affine=ranks[1],
        jaccard=ranks[2],
        mixed=ranks[3],
        primes=used,
        forecasts=n * 3,
        error=max(errors),
    )
