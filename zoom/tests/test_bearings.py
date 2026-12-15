import numpy as np
import pytest
from scipy.special import logsumexp, softmax

from src.bearings import (
    STEPS,
    Addresses,
    blocks,
    boundaries,
    choose,
    cosine,
    families,
    integrated,
    pool,
    rank,
    signals,
    weights,
)


@pytest.mark.parametrize("scale", [0.02, 1, 15, 600, 1e4])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_multiscale(scale, dtype):
    rng = np.random.default_rng(411)
    a = rng.normal(size=(6, 43)).astype(dtype) * scale
    p = np.array([0, 1, 3, 10, 11, 42, 43])
    values = integrated(a, p)
    assert np.min(np.diff(values, axis=0)) >= (-5e-6 if dtype == np.float32 else -1e-10)
    for k, heat in enumerate(STEPS):
        for j, (left, right) in enumerate(zip(p[:-1], p[1:], strict=True)):
            x = a[:, left:right].astype(float)
            if heat == 0:
                v = x.mean(axis=1)
            elif np.isinf(heat):
                v = x.max(axis=1)
            else:
                v = (logsumexp(x * heat, axis=1) - np.log(right - left)) / heat
            np.testing.assert_allclose(
                values[k, :, j],
                v,
                rtol=2e-6 if dtype == np.float32 else 2e-11,
                atol=1e-6 if dtype == np.float32 else 1.0e-10,
            )


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("size", [1, 6, 40])
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_actual_gradients(tied, size, dtype):
    rng = np.random.default_rng(84)
    k = rng.normal(size=(31, 8)).astype(dtype)
    q = rng.normal(size=(7, 8)).astype(dtype)
    p = np.array([0, 1, 4, 17, 18, 30, 31])
    u = np.array([0, 4, 5, 7])
    idf = np.array([1.0, 4.0, 2.0, 2.0, 3.0, 0.6, 1.0])
    decoder = Addresses(p, u, idf)
    output = decoder.compute(k, q, tied=tied, doc_block=size, ask_block=size)
    assert len(output) == 40
    if tied:
        x = cosine(q).astype(float) @ cosine(k).astype(float).T * np.sqrt(8)
    else:
        x = q.astype(float) @ k.astype(float).T / np.sqrt(8)
    group = np.repeat(np.arange(len(p) - 1), np.diff(p))
    onehot = np.eye(len(p) - 1)[group]
    for heat in [0.5, 1, 16]:
        tag = "05" if heat == 0.5 else str(heat)
        for name, shift in [("mass", np.zeros(len(k))), ("equal", -np.log(np.diff(p))[group])]:
            exact = softmax(x * heat + shift, axis=1) @ onehot
            np.testing.assert_allclose(pool(exact, u), output[f"{name}_t{tag}_flat"], atol=8e-6)
            mat = np.vstack(
                [
                    np.average(exact[left:right], axis=0, weights=idf[left:right])
                    for left, right in zip(u[:-1], u[1:], strict=True)
                ]
            )
            np.testing.assert_allclose(mat, output[f"{name}_t{tag}_idf"], atol=8e-6)
    np.testing.assert_allclose(output["log_t0_flat"], pool(x @ onehot / np.diff(p), u), atol=1e-6)


def test_location_derivative():
    rng = np.random.default_rng(31)
    x = rng.normal(size=(5, 17))
    end = np.array([0, 3, 4, 12, 17])
    s = dict(signals(integrated(x, end), np.diff(end)))
    offsets = np.repeat(np.arange(4), np.diff(end))
    direction = rng.normal(size=4)
    epsilon = 1e-5
    positive = logsumexp(x + epsilon * direction[offsets], axis=1)
    negative = logsumexp(x - epsilon * direction[offsets], axis=1)
    np.testing.assert_allclose(
        s["mass_t1"] @ direction, (positive - negative) / (2 * epsilon), atol=1e-9
    )


def test_equal_passages():
    ptr = np.array([0, 1, 3, 8])
    x = np.full((1, 8), 3.21)
    out = dict(signals(integrated(x, ptr), np.diff(ptr)))
    np.testing.assert_allclose(out["mass_t1"], [np.diff(ptr) / 8])
    np.testing.assert_allclose(out["equal_t1"], [[1.0 / 3] * 3])
    np.testing.assert_allclose(out["log_tmax"], [[3.21] * 3])


@pytest.mark.parametrize("size", [1, 4, 8, 23])
def test_blocks(size):
    ptr = np.array([0, 3, 4, 9, 20, 21])
    positions = []
    for doc, span, sub in blocks(ptr, size):
        assert sub[0] == 0
        assert span.stop - span.start <= size or doc.stop - doc.start == 1
        np.testing.assert_array_equal(ptr[doc], sub[:-1] + span.start)
        positions.extend(range(span.start, span.stop))
    assert positions == list(range(21))


@pytest.mark.parametrize("ptr", [[1, 2], [0, 0, 2], [0, 3, 2], [0], [0.0, 2.0]])
def test_boundaries(ptr):
    with pytest.raises(ValueError):
        boundaries(ptr, 2)


def test_weights():
    w = weights([1, 1, 1, 2, 1], [0, 3, 5], [2, 1, 6])
    np.testing.assert_allclose(w, np.log([1.5, 1.0, 3.0]) + 1.0)
    with pytest.raises(ValueError):
        weights([1, -1], [0, 2], [3])


def test_assign():
    np.testing.assert_array_equal(rank(np.array([[0, -1, 3, 3, 2]]), 3), [[2, 3, 4]])
    assert families("head09_mass_t1_flat") == ("expanded",)
    assert families("old_bm") == ()
    chosen = choose(
        {
            "native_mass_t1_flat": (5, 1),
            "native_equal_t1_flat": (5, 1),
            "head08_log_t1_flat": (5, 2),
            "hidden_log_tmax_flat": (2, 1),
            "hidden_mass_t1_flat": (1, 1),
            "v_log_t0_idf": (3, 1),
            "old_local": (50, 50),
        }
    )
    assert chosen == {
        "native": "native_equal_t1_flat",
        "expanded": "head08_log_t1_flat",
        "tied": "v_log_t0_idf",
        "hidden": "hidden_log_tmax_flat",
        "maximum": "hidden_log_tmax_flat",
    }


def test_reverse_ranking():
    v = integrated(np.array([[1.0, 1.0, -2.0, 2.0]]), np.array([0, 2, 4]))
    assert v[0, 0, 0] > v[0, 0, 1] and v[-1, 0, 0] < v[-1, 0, 1]
