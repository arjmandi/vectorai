from itertools import product

import numpy as np
import pytest

from src.edge_data import pairs, row
from src.edge_law import DENOM, MODES, QUANT, SCALE, Law, Panel, components, quantize, reverse_order
from src.native import extension


def exhaustive(w, matrix, fee):
    n = len(w)
    best = 0
    chosen = 0
    edges = list(zip(*matrix.nonzero(), strict=True))
    for mask in range(1 << n):
        if any((mask >> int(i)) & 1 and not (mask >> int(j)) & 1 for i, j in edges):
            continue
        value = sum(int(a) * DENOM - int(fee) for i, a in enumerate(w) if mask >> i & 1)
        if value > best:
            chosen = mask
            best = value
        elif value == best:
            chosen &= mask
    return tuple(bool(chosen >> i & 1) for i in range(n))


@pytest.mark.parametrize("n", range(1, 11))
def test_law(n):
    rng = np.random.default_rng(20260 + n)
    for k in range(7):
        a = (rng.random((n, n)) < k / 37).astype("i")
        net = extension("edge_hull").System(a)
        weights = rng.integers(0, QUANT + 1, size=(24, n), dtype="i")
        weights[0].fill(0)
        weights[1].fill(QUANT)
        weights[2:4] %= 3
        z = net.project(weights)
        np.testing.assert_array_equal(z.sum(1), weights.sum(1) * DENOM)
        for i, j in zip(*a.nonzero(), strict=True):
            assert (z[:, i] <= z[:, j]).all()
        checks = [0, 1, SCALE - 1, SCALE, *map(int, z[17]), *map(int, z[2])]
        for fee in checks:
            if fee > 0:
                np.testing.assert_array_equal(net.direct(weights, fee - 1), z > fee - 1)
            np.testing.assert_array_equal(net.direct(weights, fee), z > fee)
        for k in (0, 1, 2, 17):
            for p in (z[k, k % n], max(0, z[k, k % n] - 1)):
                assert exhaustive(weights[k], a, p) == tuple(z[k] > p)


def test_all_three_node_implications():
    W = np.array(list(product(range(3), repeat=3)), "i")
    for x in product((0, 1), repeat=6):
        a = np.zeros((3, 3), "i")
        a[~np.eye(3, dtype=bool)] = x
        engine = extension("edge_hull").System(a)
        y = engine.project(W)
        for v in np.unique(y):
            np.testing.assert_array_equal(engine.direct(W, int(v)), y > v)
            if v:
                np.testing.assert_array_equal(engine.direct(W, int(v - 1)), y >= v)


@pytest.mark.parametrize("n", range(1, 43))
def test_coordinates(n):
    a, b = pairs(n)
    rev = reverse_order(n)
    assert np.array_equal(a, b[rev]) and np.array_equal(b, a[rev])
    assert np.array_equal(rev[rev], np.arange(len(rev)))
    for i, (h, t) in enumerate(zip(a, b, strict=True)):
        assert row(h, t, n) == i


def toy():
    c = np.zeros(96, "l")
    c[:4] = [27, 57, 103, 10]
    v = np.zeros((96, 192), "l")
    v[0, 97] = 27
    v[1, 2] = 57
    v[3, 1] = 10
    return Law(c, v)


def test_transitive_in_both_directions():
    law = toy()
    assert len(law.groups) == 2 and len(law.rules) == 2
    raw = np.zeros((6, 96), bool)
    raw[3, 0] = True
    raw[5, 3] = True
    cover = law.expanded(raw, reverse_order(3))
    assert cover.sum() == 4 and cover[5, 1] and cover[5, 2]
    panel = Panel(law, [3], np.flatnonzero(cover))
    out = panel.fields(quantize([1, 0, 0.5, 0.75]), [0, SCALE // 2, SCALE])
    assert tuple(out) == MODES
    np.testing.assert_array_equal(out["field"], np.array([0.5, 0.5, 0.5, 0.75]) * SCALE)
    np.testing.assert_array_equal(out["upper"], np.array([1.0, 1.0, 1.0, 0.75]) * SCALE)
    np.testing.assert_array_equal(out["lower"], np.array([0.0, 0.0, 0.5, 0.75]) * SCALE)
    assert panel.violations(out["field"]) == 0 and panel.violations(out["direct"]) == 2
    with pytest.raises(ValueError):
        Panel(law, [3], np.flatnonzero(raw))


def test_different_sizes_same_property():
    law = toy()
    revs = [reverse_order(n) for n in (2, 1, 4, 0, 3)]
    pieces = []
    for rev in revs:
        proposed = np.zeros((len(rev), 96), bool)
        proposed[::3, 0] = True
        proposed[1::4, 2] = True
        pieces.append(law.expanded(proposed, rev))
    mask = np.concatenate(pieces)
    idx = np.flatnonzero(mask)
    panel = Panel(law, [2, 1, 4, 0, 3], idx)
    w = quantize(np.random.default_rng(9021).random(len(idx)))
    z = panel.fields(w, range(1, SCALE, 12345679))
    assert not panel.violations(z["field"])
    assert not panel.violations(z["upper"])
    assert not panel.violations(z["lower"])
    assert np.all(z["lower"] <= z["field"])
    assert np.all(z["field"] <= z["upper"])


def test_invalid_and_empty():
    lib = extension("edge_hull")
    for n in (0, 11):
        with pytest.raises(ValueError):
            lib.System(np.eye(n, dtype="i"))
    with pytest.raises(ValueError):
        lib.System(np.array([[2]], dtype="i"))
    with pytest.raises(ValueError):
        components(np.ones((11, 11)))
    with pytest.raises(ValueError):
        quantize([0.0, np.inf])
    with pytest.raises(ValueError):
        quantize([-0.01])
    m = lib.System(np.eye(1, dtype="i"))
    with pytest.raises(ValueError):
        m.project(np.array([[QUANT + 1]], dtype="i"))
    with pytest.raises(ValueError):
        m.direct(np.array([[1]], dtype="i"), -1)
    with pytest.raises(ValueError):
        Panel(toy(), [3], np.array([2, 2]))
    with pytest.raises(ValueError):
        Panel(toy(), [3], np.array([576]))
    empty = Panel(toy(), [], np.array([], dtype=int))
    assert not empty.fields(quantize([]))["field"].size
