"""Independent finite checks of adaptive routing and pooled comparisons."""

from itertools import product

import numpy as np
import pytest
import selective_wire as selective
from pool_field import Field, identify, observed
from pool_wire import contrasts, features, graph, measure, pack_observations, read
from qa_head import norm
from test_surface import sample


def break_bytes(w):
    yield w[:-1]
    yield w + b"\0"
    yield b""
    for j in (0, 5, 7, 9, 13, 16, 24, 28, 32, len(w) - 1):
        bad = bytearray(w)
        bad[j] ^= 1
        yield bytes(bad)


@pytest.mark.parametrize("layout", [(2, 2), (4, 1), (32, 1), (128, 2)])
def test_selective(layout):
    p, g, x = sample(51)
    w, r = selective.write(g, x, p, 153, layout)
    dec, idx, edges = selective.read(w, p)
    assert np.array_equal(g, dec["g"])
    assert np.all(x * dec["signs"] >= 0.0)
    assert np.array_equal(edges > 0, selective.relations(x[idx], layout[1]) >= 0)
    assert len(idx) == r["sites"] and len(w) == 153
    assert (np.diff(idx) > 0).all()
    for b in break_bytes(w):
        with pytest.raises(ValueError):
            selective.read(b, p)


def test_orientation_and_scale():
    rng = np.random.default_rng(8145)
    d = norm(rng.normal(size=(56, 32)))
    idx = np.arange(len(d)).reshape(-1, 2)
    np.testing.assert_allclose(contrasts(d[idx[:, 0]], d, idx), 1.0, atol=1.0e-6)
    np.testing.assert_allclose(contrasts(d[idx[:, 1]], d, idx), -1.0, atol=1.0e-6)


@pytest.mark.parametrize("kind", ["minimum", "sum", "separate"])
def test_envelope(kind):
    n = 39
    p, g, v = sample(n)
    rng = np.random.default_rng(783)
    x = norm(rng.normal(size=(n, 24)))
    d = norm(rng.normal(size=(p["groups"].size, 24)))
    data = features(g, v, x, d, p, 113, 24)
    method = "individual" if kind == "separate" else "field"
    w = pack_observations(data, p, kind, method)
    assert len(w) == 113
    observed_packet = read(w, p)
    for k in ("ids", "logits", "link"):
        assert np.array_equal(data[k], observed_packet[k])
    f = Field(observed_packet)
    if kind == "minimum":
        y = observed(data["link"], data["z"] < 0.0, 24) > 0
        assert np.array_equal(y, f.observation)
    elif kind == "separate":
        assert np.array_equal(f.predict()[f.selected], data["z"][f.selected] < 0.0)
    assert np.isfinite(f.output(f.predict())).all()
    for b in break_bytes(w):
        with pytest.raises(ValueError):
            read(b, p)


def test_binary_proof_exhaustive():
    links = graph(7, 8, 2)
    table = {}
    for state in product((False, True), repeat=7):
        x = np.array(state)
        measured = measure(np.where(x, -1.0, 1.0), links, 8, "minimum")
        table.setdefault(tuple(measured), []).append(x)
    for y in product((False, True), repeat=8):
        possible, forced, ok = identify(links, np.array(y))
        assert ok == (y in table)
        if ok:
            np.testing.assert_array_equal(possible, np.any(table[y], axis=0))
            np.testing.assert_array_equal(forced, np.all(table[y], axis=0))
            assert (len(table[y]) == 1) == np.array_equal(possible, forced)


def test_transfer_enumerated():
    link = graph(9, 8, 2)
    rng = np.random.default_rng(12)
    z = rng.normal(size=link.shape)
    packet = dict(
        ids=np.arange(18).reshape(9, 2),
        method="field",
        y=np.arange(8) % 2 == 0,
        selected=None,
        logits=-np.arange(18).reshape(9, 2).astype(float),
        link=link,
    )
    f = Field(packet, eps=0.1)
    result = f.transfer(z)
    for layer, i in np.ndindex(link.shape):
        group = link[layer, i]
        others = [j for j in range(9) if j != i and link[layer, j] == group]
        prob = 1.0 / (1.0 + np.exp(-(f.prior[others] + z[1 - layer, others])))
        # Explicit sum over the other binary choices in this group.
        likelihood = np.zeros(2)
        for mask in product((False, True), repeat=len(others)):
            pressure = np.prod(np.where(mask, prob, 1.0 - prob))
            for active in (False, True):
                correct = (active or any(mask)) == packet["y"][group]
                likelihood[int(active)] += pressure * (0.9 if correct else 0.1)
        np.testing.assert_allclose(
            result[layer, i], np.log(likelihood[1] / likelihood[0]), atol=1.0e-10
        )


def test_padding_inside_wrappers():
    n = 39
    p, g, v = sample(n)
    rng = np.random.default_rng(430)
    x = norm(rng.normal(size=(n, 24)))
    d = norm(rng.normal(size=(p["groups"].size, 24)))
    data = features(g, v, x, d, p, 2048, 24)
    assert data["rate"]["padding"] > 0
    w = pack_observations(data, p)
    assert np.array_equal(read(w, p)["ids"], data["ids"])
    bad = bytearray(w)
    bad[-4] = 1
    with pytest.raises(ValueError):
        read(bad, p)
    other, rate = selective.write(g, v, p, 2048, (4, 2))
    assert rate["padding"] > 0
    base, _, _ = selective.read(other, p)
    assert np.array_equal(base["g"], g)
    assert (base["signs"] != 0).all()
