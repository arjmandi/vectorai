from fractions import Fraction as Q
from itertools import product

import numpy as np
import pytest

from src.claim_integer import BINS, IntegerChain, Prefix


@pytest.mark.parametrize("seed", range(128))
def test_outward_enclosures(seed):
    g = np.random.default_rng(seed)
    n = 2 + seed % 10
    d = int(g.integers(1, 7))
    p = g.random((n, d))
    q = p + (1 - p) * g.random(p.shape)
    p[::3] = np.ldexp(p[::3], -43)
    q[1::4, :] = 1
    if seed % 4 == 0:
        q[-1] = p[-1] = 1.0
    obj = IntegerChain(p, q)
    z = [Q(0)] * n
    for j in range(d):
        m = Q(0)
        column = []
        for i in range(n):
            u, v = Q(float(p[i, j])), Q(float(q[i, j]))
            m = u + (v - u) * m
            column.append(m)
        total = sum(column)
        for i in range(n):
            z[i] += column[i] / total / d
    assert obj.order.size == n
    for rank, i in enumerate(obj.order):
        assert int(obj.lower[rank]) <= z[i] * obj.denominator <= int(obj.upper[rank])
    if obj.gap:
        assert [z[i] for i in obj.order] == sorted(z, reverse=True)
    for h in range(1, n + 1):
        assert min(sum(sorted(int(x * BINS) for x in p[:, j])[:h]) for j in range(d)) == int(
            obj.hidden[h]
        )
        assert obj.lo(h) <= sum(z[i] for i in obj.order[:h]) * obj.denominator <= obj.hi(h)
        assert obj.partial_rate(h) <= sum(sorted(z)[:h]) / h
    assert obj.minimum == min(sum(int(x * BINS) for x in row) for row in p)


def truth(p, q, alpha):
    # Independent joint enumeration of paths and displays with exact probabilities.
    n, d = p.shape
    rows = list(product(range(2), repeat=n))
    complete = [Q(0)] * len(rows)
    partial = [Q(0)] * len(rows)
    for j in range(d):
        law = []
        for path in rows:
            prob = Q(1)
            for i, yes in enumerate(path):
                x = Q(float((q if i and path[i - 1] else p)[i, j]))
                prob *= x if yes else 1 - x
            law.append(prob)
        assert sum(law) == 1
        total = sum(prob * sum(row) for prob, row in zip(law, rows, strict=True))
        sums = [
            sum(yes * prob for yes, prob in zip(col, law, strict=True))
            for col in zip(*rows, strict=True)
        ]
        for i in range(n):
            # A subset sum over all possible requirement sets.
            for s in range(len(rows)):
                if s & (1 << i):
                    law[s] += law[s ^ (1 << i)]
        for i, row in enumerate(rows):
            complete[i] += (law[i] - law[0]) / (1 - law[0]) / d
            partial[i] += sum(a * b for a, b in zip(row, sums, strict=True)) / total / d
    for a in alpha:
        hull = []
        by_size = [(Q(-1), None)] * (n + 1)
        for row, F, P in zip(rows, complete, partial, strict=True):
            i = sum(row)
            score = a * F + (1 - a) * P
            if score > by_size[i][0]:
                by_size[i] = (score, row)
        for i, (score, row) in enumerate(by_size):
            while len(hull) > 1:
                b, y, _ = hull[-1]
                c, z, _ = hull[-2]
                if (y - z) * (i - b) > (score - y) * (b - c):
                    break
                hull.pop()
            hull.append((i, score, row))
        yield a, hull, complete


@pytest.mark.parametrize("seed", range(60))
def test_every_price_small_proof(seed):
    g = np.random.default_rng(411 + seed)
    n = 8
    # Strong requirements leave very little chance of surviving five omissions.
    p = (g.permutation(np.arange(n) * 3) + 232)[:, None] / 256.0
    q = np.minimum(1, p + g.integers(0, 8, p.shape) / 2048.0)
    if seed % 3 == 0:
        p = np.c_[p, p]
        q = np.c_[q, p[:, 0]]
    obj = IntegerChain(p, q)
    proof = obj.prove(5, "0.022", "0.20")
    assert proof.proved
    for a, hull, full in truth(
        p, q, [Q(0), Q(11, 500), Q(3, 125), Q(1, 40), Q(1, 25), Q(1, 5), Q(1)]
    ):
        lo, hi = obj.supports(a, proof)
        assert lo <= len(hull) - 2 <= hi
        for expected, (k, _, mask) in enumerate(hull[:-1]):
            assert k == expected
            assert np.all(np.asarray(mask)[obj.order[:k]])
            if a and k:
                assert a <= obj.transition(k, proof)[1]
        for i, value in enumerate(full):
            h = n - i.bit_count()
            assert value <= obj.ceiling(h)
            if h:
                assert 1 - value >= h * obj.loss_rate(h, h)


def test_refuse_unproved_weights_ties_bad_inputs():
    obj = IntegerChain([[0.5]] * 8, [[0.5]] * 8)
    proof = obj.prove(5, "0.005", "0.4")
    assert not proof.proved
    with pytest.raises(ValueError):
        obj.supports("0.3", proof)
    with pytest.raises(ValueError):
        obj.transition(1, proof)
    for h, a, b in [(0, 0, 1), (8, 0.05, 0.4), (1, 0.1, 0.2), (3, 0.2, 0.1), (2, -1, 0.4)]:
        with pytest.raises(ValueError):
            obj.prove(h, a, b)
    for p, q in [
        ([[0]], [[1]]),
        ([[0.5]], [[0.4]]),
        ([[0.1]], [[2.0]]),
        ([[1.0]], [[float("nan")]]),
        ([[0.1]], [[0.1, 0.4]]),
    ]:
        with pytest.raises(ValueError):
            IntegerChain(p, q)
    vals = np.array([2**64 - 1, 2**64 - 1, 2**40], dtype=np.uint64)
    assert Prefix(vals)(3) == 2**65 - 2 + 2**40
