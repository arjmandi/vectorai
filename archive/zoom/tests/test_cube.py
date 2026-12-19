from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from math import prod
from random import Random

import pytest

from src.cube import (
    bits,
    check_cut,
    direct,
    envelope,
    grid,
    levels,
    min_drop,
    parents,
    path,
    peak,
    predecessors,
    price,
    regret,
    response,
    size,
    spectrum,
    try_drop,
)


def check(v):
    m = size(v)
    upper = levels(v)
    err, pair, g = envelope(v)
    assert err * 2 == max(x - y for i, x in enumerate(v) for j, y in enumerate(v) if i & j == i)
    assert pair[0] & pair[1] == pair[0]
    assert v[pair[0]] - v[pair[1]] == 2 * err
    assert max(abs(x - y) for x, y in zip(g, v, strict=True)) == err
    assert all(g[i] <= g[j] for j in range(len(v)) for i in parents(j))
    loss = [upper[j.bit_count()] - u for j, u in enumerate(v)]
    paths = list(predecessors(len(v) - 1))
    d, p, w = min_drop(v)
    cert = regret(v)
    assert d == peak(v, p) == min(peak(v, q) for q in paths)
    assert d <= err * 2
    assert p in paths and w[-1] is None
    assert cert.value == min(max(loss[t] for t in q) for q in paths)
    assert cert.sum_value == sum(loss[t] for t in cert.sum_path)
    assert cert.sum_value == min(sum(loss[t] for t in q) for q in paths)
    a = spectrum(v)
    assert price(a) == direct(v)
    assert sum(price(a)) == v[-1] - v[0]
    assert grid(a, m) == v
    for k in range(m + 1):
        ap = grid(a, k)
        assert sum((x - y) ** 2 for x, y in zip(ap, v, strict=True)) == len(v) * sum(
            y**2 for i, y in enumerate(a) if i.bit_count() > k
        )
    for q in (p, cert.path, cert.sum_path):
        for t, s in zip(q, q[1:], strict=False):
            u, grad = response(a, tuple(t >> i & 1 for i in range(m)))
            assert u == v[t]
            assert u + grad[(t ^ s).bit_length() - 1] == v[s]


@pytest.mark.parametrize("m", [1, 2, 3])
def test_all_binary(m):
    for v in product((F(0), F(1)), repeat=2**m):
        check(v)


@pytest.mark.parametrize("m", [4, 5, 6])
def test_random(m):
    rnd = Random(9348 + m)
    for _ in range(24):
        check(tuple(F(rnd.randrange(21), 20) for _ in range(1 << m)))


def test_different_obstructions():
    v = tuple(max(F(i & 1, 2), F((i & 6) == 6)) for i in range(8))
    assert not envelope(v)[0]
    cert = regret(v)
    assert cert.value == F(1, 2)
    with pytest.raises(ValueError):
        check_cut(v, replace(cert, reachable=frozenset({0})))
    with pytest.raises(ValueError):
        check_cut(v, replace(cert, path=(0, 1, 6, 7)))
    with pytest.raises(ValueError):
        check_cut(v, replace(cert, value=F(3, 10)))
    u = tuple(F(i.bit_count() == 1) for i in range(8))
    assert min_drop(u)[0] == 1
    assert not regret(u).value
    assert envelope(u)[0] == F(1, 2)


def test_diagonal_invisible():
    v = []
    for s in range(16):
        a, b, c, d = [s >> i & 1 for i in range(4)]
        v.append(F(1 + (a - b) * (c - d), 2))
    four = spectrum(v)
    assert min(v) == 0 and max(v) == 1
    assert price(four) == (0, 0, 0, 0)
    for t in range(21):
        assert response(four, [F(t, 20)] * 4) == (F(1, 2), (0, 0, 0, 0))


def test_grid_off_vertices():
    v = tuple(F(i, 27) ** 2 for i in range(16))
    a = spectrum(v)
    p = tuple(F(i, 7) for i in (0, 3, 7, 5))
    value, grad = response(a, p)

    def mass(s, skip=-1):
        return prod(x if s >> j & 1 else 1 - x for j, x in enumerate(p) if j != skip)

    assert value == sum(x * mass(s) for s, x in enumerate(v))
    for j in range(4):
        assert grad[j] == sum(
            (v[s | (1 << j)] - x) * mass(s, j) for s, x in enumerate(v) if not s >> j & 1
        )


def test_long_drop():
    v = tuple(1 - F(s.bit_count(), 4) for s in range(16))
    assert envelope(v)[0] == F(1, 2)
    assert min_drop(v)[0] == 1
    assert max(v[t] - v[s] for s in range(16) for t in parents(s)) == F(1, 4)


def test_invalid():
    for call in (
        lambda: size([0]),
        lambda: size([0, 1, 2]),
        lambda: envelope((0, 2)),
        lambda: size([0, float("nan")]),
        lambda: list(bits(-1)),
        lambda: path([1, 1]),
        lambda: path([3]),
        lambda: grid([0, 1], 2),
        lambda: response([1, 2], [2]),
        lambda: try_drop([0, 1], -1),
    ):
        with pytest.raises(ValueError):
            call()
