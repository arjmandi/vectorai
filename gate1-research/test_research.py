"""Wire, role propagation, rate and audit regressions."""

import math
from types import SimpleNamespace

import context_code as context
import kv_code
import memory_code as mem
import natural_code as nat
import numpy as np
import owner_code as own
import pytest
import scene_codec as sc
import trellis
from factor_lab import law
from first import bounds

import factor_code as fc


def corrupt(wire):
    for i in (0, 7, 28, 32, len(wire) - 1):
        a = bytearray(wire)
        a[i] ^= 1
        yield bytes(a)


def test_collision():
    c = np.array([[0.0, -0.0], [0, 0], [1e-14, 0], [0, 0]])
    t = SimpleNamespace(facts=[1, 2, 2, 2], slots=np.arange(4)[:, None])
    result = bounds(c, np.arange(4.0)[:, None], t)
    assert result["distinct"] == 2
    assert result["facts"] == dict(conflicts=1, forced=1)
    assert result["wording"] == dict(conflicts=1, forced=2)
    assert result["sse_floor"] == pytest.approx(14 / 3)


def test_factor_inverse():
    rng = np.random.default_rng(413)
    x = rng.normal(size=(90, 24))
    g = fc.Grid(np.array([[i % 2, i % 5] for i in range(10)]))
    ids = np.arange(24)
    theta = g.fit(x, ids, "ode")
    p = g.expand(ids, theta)
    assert np.linalg.norm(g.analyze(law.endpoint(p, "ode") - x)[ids]) < 1e-4
    wire = fc.encode(g, ids, theta, "ode", 5, 512, 0)
    assert len(wire) == 512
    assert fc.solve(wire).shape == x.shape
    for bad in corrupt(wire):
        with pytest.raises(ValueError):
            fc.read(bad)


def test_scene_streams():
    rng = np.random.default_rng(321)
    for n in (1, 17, 60, 349, 420):
        digits = rng.integers(sc.BASES, size=(n, 7))
        styles = rng.integers(sc.STYLE, size=(n, 7))
        for x in (digits, np.repeat(digits[:1], n, axis=0)):
            wire, cost = sc.encode(x, styles, 2048)
            assert len(wire) == 2048
            f, pos, s, m = sc.read(wire)
            assert np.array_equal(s, styles[: cost["full_scenes"]])
            assert np.array_equal([sc.analyze(row)[0] for row in f.reshape(n, 9, 5)], x)
            for bad in corrupt(wire):
                with pytest.raises(ValueError):
                    sc.read(bad)
    assert math.prod(sc.BASES) == 2508226560
    assert math.prod(sc.STYLE) == 30000
    assert sc.width(349, sc.BASES + sc.STYLE) <= 2016 < sc.width(350, sc.BASES + sc.STYLE)
    assert sc.width(355, sc.BASES + sc.STYLE) <= 2048 < sc.width(356, sc.BASES + sc.STYLE)
    assert sc.width(516, sc.BASES) <= 2016 < sc.width(517, sc.BASES)


def test_context_stream():
    ids = np.arange(240) % 23
    data = context.encode(ids, 23, 9, 0, "ode", 0, 200)
    assert np.array_equal(context.read(data)[4], ids)
    for w in corrupt(data):
        with pytest.raises(ValueError):
            context.read(w)


def test_rans_roundtrip():
    rng = np.random.default_rng(776)
    cells = np.array([[0, 1, 1, -1, -1], [2, 1, -1, 1, -1], [4, -1, -1, 1, 3], [3, -1, -1, 1, -1]])
    params = rng.integers(-3000, 3000, (5, 24))
    ids = rng.integers(4, size=300)
    blob = mem.compress(ids, cells, params)
    assert np.array_equal(ids, mem.decompress(blob, len(ids), cells, params))
    for bad in (blob[:-1], blob + b"x"):
        with pytest.raises(ValueError):
            mem.decompress(bad, len(ids), cells, params)
    freq = np.array([1, 1, 900, 65536 - 902])
    wire = nat.encode(ids, freq, 1, "ode", 512)
    prior = dict(tag=[1, 5, 4], centers=np.zeros((4, 384)), frequency=freq)
    assert np.array_equal(nat.read(wire, prior)[0], ids)
    for bad in corrupt(wire):
        with pytest.raises(ValueError):
            nat.read(bad, prior)


@pytest.mark.parametrize("length", [1, 3, 10, 19])
def test_role_product(length):
    stream = [(2, int(own.PEERS[0]), -1, 0, -1)]
    expected = []
    for i in range(length):
        stream.append((4, -1, -1, 0, 1))
        expected.append(own.PEERS[i % 4])
    sites = np.array(stream)
    for m in ["ode", "scan"]:
        u = own.ownership(sites, m)
        assert np.array_equal(u.argmax(1), expected)
        assert u.max(1).min() > 0.9
    if length > 1:
        sites[2, 1] = own.PEERS[3]
        assert np.array_equal(
            own.ownership(sites, "ode").argmax(1), own.ownership(sites, "scan").argmax(1)
        )


def test_repair_cost_and_effect():
    a, b, c = own.PEERS[:3]
    f = np.array([[2, a, -1, 0, -1], [4, b, -1, 0, c]])
    cells = own.simplify(f)
    prior = dict(task=5, cells=cells, coef=np.zeros((5, 24), int), people=own.PEERS)
    for repair in (False, True):
        wire, meta = own.encode(f, prior, "ode", 128, repair)
        assert meta["patch_bytes"] == 3 * repair
        sites, _ = own.read(wire, prior)
        assert sites[1, 1] == (b if repair else -1)
        for bad in corrupt(wire):
            with pytest.raises(ValueError):
                own.read(bad, prior)


def test_trellis_optimal_small():
    rng = np.random.default_rng(672)
    cost = rng.random((5, 6))
    for bits in (0, 3, 7, 9):
        blob = trellis.best_path(cost, bits)
        val = cost[np.arange(5), trellis.restore(blob, 5, bits)].sum()
        # Exhaustive small-path control.
        table = trellis.transitions()

        def trial(num, bits=bits, table=table):
            s = 0
            value = 0.0
            for i, b in enumerate(trellis.schedule(5, bits)):
                num, idx = divmod(num, 1 << int(b))
                prev, s = divmod((s << int(b)) + idx, trellis.STATES)
                value += cost[i, table[b][1][s, prev]]
            return value

        assert val == pytest.approx(min(map(trial, range(1 << bits))))


def test_asymmetric_axes():
    k = np.broadcast_to(np.arange(32, dtype=float), (12, 96, 32))
    v = np.repeat(np.arange(96)[None, :, None], 32, axis=2).repeat(12, 0)
    wire = kv_code.encode(k, v, None, "midpoint", 32768)
    z = kv_code.solve(wire, np.ones((4, 12, 32)))
    np.testing.assert_allclose(z, 47.5)
    for bad in corrupt(wire):
        with pytest.raises(ValueError):
            kv_code.solve(bad, np.ones((4, 12, 32)))
