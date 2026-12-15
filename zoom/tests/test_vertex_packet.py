from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

from src import vertex_columns as columns
from src import vertex_texture as texture
from src.vertex_atlas import SIZE, Atlas, V, calibrate, components, fit
from src.vertex_bits import Source, seal
from src.vertex_data import D, N
from src.vertex_packet import (
    Expanded,
    choose,
    correction,
    design,
    linear,
    restore,
)
from src.vertex_support import combine, direct

KEY = sha256(b"fixed test origin").digest()


@pytest.fixture(scope="module")
def background():
    rng = np.random.default_rng(9072)
    u = rng.normal(size=(D, D))
    w, s = components(u @ u.T + np.eye(D))
    e = np.zeros(D)
    e[0] = 1
    atlas = Atlas(
        rng.normal(0, 0.01, (V, D)),
        e * 0.9,
        e * 0.05,
        e,
        e * 0.92,
        (s / s.mean()) ** 0.35,
        np.ones(D) * 0.03,
        w,
        np.eye(D),
    )
    return Atlas.read(atlas.export())


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(4546)
    p = np.r_[0, np.cumsum(rng.integers(30, 112, 83))]
    x = rng.normal(0, 0.02, (p[-1], D)).astype("f")
    words = rng.integers(111, 321, len(x), dtype="u2")
    words[p[:-1]] = 101
    words[p[1:] - 1] = 102
    words[p[:-1] + 1] = 2
    x[:, 0] += 0.85
    q = rng.normal(0, 0.03, (10, N, D)).astype("f")
    q[:, :, 0] += 0.96
    d = combine(x, p, words)
    return x, p, d, q, direct(q, x, p)


def test_wrong_training_support():
    with pytest.raises(ValueError):
        fit([16])
    with pytest.raises(ValueError):
        fit([0, 0])


def test_shared(background):
    raw = background.export()
    nxt = Atlas.read(raw)
    assert len(raw) == SIZE and nxt.key == background.key
    with pytest.raises(ValueError):
        Atlas.read(raw[:-1])
    with pytest.raises(ValueError):
        Atlas.read(seal(b"0" + raw[1:-32]))
    with pytest.raises(ValueError):
        Atlas.read(replace(background, axis=np.zeros(D)).export())


@pytest.mark.parametrize("rate", [3, 65, 123, 195, 359, 768])
def test_axis_budget(background, rate):
    rng = np.random.default_rng(89)
    x = rng.normal(0, 0.02, (51, D))
    b = columns.axis_code(x, background, rate)
    assert len(b) == columns.length(len(x), rate)
    r = Source(b)
    v = columns.axis_decode(r, background, len(x), rate)
    r.finish()
    assert v.shape == x.shape and np.isfinite(v).all()
    if rate == 768:
        assert np.linalg.norm(v - x) / np.linalg.norm(x) < 0.04
    if rate * len(x) % 8:
        with pytest.raises(ValueError):
            columns.axis_decode(Source(b[:-1] + bytes([b[-1] | 128])), background, len(x), rate)


def test_stationarity():
    rng = np.random.default_rng(148)
    x = rng.normal(0, 0.1, (55, D))
    y = rng.normal(0, 0.01, (55, 6))
    v = rng.normal(0, 0.01, (6, D))
    s, b, mu = calibrate(x, y, v, 1.3)
    z = x - mu
    err = z @ s.T + b - y
    rho = 1.3 * np.sum(z * z) / D
    np.testing.assert_allclose(z.T @ err + rho * (s - v).T, 0.0, atol=1e-14)
    np.testing.assert_allclose(err.mean(0), 0.0, atol=1e-14)
    with pytest.raises(ValueError):
        calibrate(x, y, v, 0)
    with pytest.raises(ValueError):
        calibrate(np.zeros_like(x), y, v, 0.1)


@pytest.mark.parametrize("width", [0, 1, 3, 7, 10, 14, 26])
def test_residual(background, sample, width):
    x, p, d, q, target = sample
    body = texture.write_words(d, d.vectors, background, width)
    tex = texture.Texture(body, len(d.slots), width)
    assert len(body) == texture.bytes_needed(len(d.slots), width)
    allrows = tex.decode(slice(None), background)
    np.testing.assert_allclose(
        tex.decode(np.array([1, 0, 9]), background), allrows[[1, 0, 9]], atol=2e-6
    )
    if not width:
        assert not allrows.any()
    if width == 26:
        u = d.individual - d.vectors[d.slots]
        assert np.linalg.norm(u - allrows) / np.linalg.norm(u) < 0.45
    with pytest.raises(ValueError):
        texture.Texture(body + b"x", len(d.slots), width)


@pytest.mark.parametrize(
    ("rate", "detail"), [(3, 0), (3, 1), (4, "extra"), (6, "extra"), (12, "extra"), (24, "extra")]
)
def test_round_trip(background, sample, rate, detail):
    x, p, d, q, full = sample
    layout = design(d, len(x), background, KEY, rate, detail)
    reduced = layout.index.apply(q)
    for mode in ("original_anchor", "gradient", "ordinary", "shrink_anchor", "mean_only"):
        raw = correction(layout, background, d, q, full, reduced, mode, 1.5)
        record = restore(raw, background, KEY)
        assert record.plan == layout.plan
        assert len(raw) == record.plan.nbytes <= rate * len(x)
        scores = record.evaluate(q)
        np.testing.assert_array_equal(scores.value, record.affine(q) + reduced.value)
        assert scores.probes == reduced.probes
        if isinstance(record.index, Expanded):
            ids = np.array([5, 2, 1])
            v, ptr = record.index.rows(ids)
            s = direct(q, v, ptr)
            np.testing.assert_allclose(s.value, reduced.value[:, ids], atol=1e-6)
            np.testing.assert_allclose(s.slope, reduced.slope[ids], atol=1e-6)
    with pytest.raises(ValueError):
        restore(raw, background, bytes(32))
    with pytest.raises(ValueError):
        restore(raw[:-2], background, KEY)
    with pytest.raises(ValueError):
        restore(seal(raw[:-32] + b"0"), background, KEY)


def test_linear(background, sample):
    x, p, d, q, target = sample
    alt = linear(len(x), background, KEY, 3, q, target, 0.2)
    reader = restore(alt, background, KEY)
    s = reader.evaluate(q)
    assert reader.index is None and s.probes == s.opened == 0
    np.testing.assert_array_equal(s.value, reader.affine(q))
    assert len(alt) <= 3 * len(x)
    with pytest.raises(ValueError):
        choose(40, 8, 2, 15, 21, 3, 1)
    with pytest.raises(ValueError):
        choose(400, 8, 2, 15, 21, 3, 2)
