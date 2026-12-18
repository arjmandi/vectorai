from types import SimpleNamespace

import numpy as np
import pytest

from src.mimosa_features import (
    RANK,
    Record,
    Source,
    count_intervals,
    directional,
    labels,
    statistics,
)
from src.mimosa_fit import FEATURES, HEADS, AdamW, fit, forward, initialize, score, step


def demo(seed=41):
    rng = np.random.default_rng(seed)
    p = np.arange(11) * 6
    sample = Record(
        12, p, p[:-1], rng.normal(size=(60, 9)).astype("f"), rng.normal(size=(10, 4)).astype("f")
    ).check()
    marks = np.array([[0, 0, 4], [3, 18, 19]])
    return sample, marks


def test_cutoffs_and_coordinate_translations():
    ptr = np.array([0, 225, 228, 230, 235, 252])
    c = np.array([[0, 0, 0, 0, 224], [0, 0, 0, 0, 225], [1, 0, 2, 0, 1]])
    x, n = labels(ptr, c, 0)
    assert x.tolist() == [[0, 0, 224]] and n == 1
    x, n = labels(ptr, c, 1)
    assert x.tolist() == [[2, 228, 229]] and n == 0
    assert count_intervals(ptr).tolist() == [225 * 226 // 2 - 1, 6, 3, 15, 153]
    with pytest.raises(ValueError):
        labels(ptr, np.array([[0, 1, 1, 0, 3]]), 0)
    with pytest.raises(ValueError):
        labels(ptr, np.array([[0, 0, 1, 0, 4]]), 0)


def test_directional_resets_at_every_passage():
    ptr = np.array([0, 19, 20, 52])
    x = np.arange(52).reshape(-1, 1).astype("f")
    full = list(directional(x, ptr))
    assert full[2][19] == full[3][19] == 0 and full[4][20] == full[5][-1] == 0
    assert full[0][20] == 0 and full[1][18] == 0
    assert full[2][36] == 33 and full[3][36] == 39
    x[:20] = 2**65
    for a, b in zip(full, directional(x, ptr), strict=True):
        np.testing.assert_array_equal(a[20:], b[20:])


def book_example(query):
    book = SimpleNamespace(
        chunks=["It was not Alice.", "Where was she?", "She left.", "Home again.", "Now."],
        questions=[query, "Who left?"],
    )
    ptr = np.array([0, 4, 7, 9, 11, 12])
    p = np.concatenate((ptr[:-1], ptr + 12))
    ids = np.tile(np.arange(5), (2, 1))
    v = np.zeros((10, 8), int)
    v[:, 0] = np.arange(10)
    v[:, 3] = np.tile(ptr[:-1], 2)
    v[:, 4] = np.tile(ptr[1:], 2)
    data = SimpleNamespace(index=ids, meta=v, words=p)
    return Source.from_book(17, book, data, np.repeat(ids[:, None], len(RANK), axis=1), RANK)


def test_no_cross_question_or_training_kind_input():
    v, w = book_example("Where was Alice?"), book_example("Who?")
    t = np.random.default_rng(42).standard_normal((24, 68)).astype("f2")
    x = v.inputs(t, 1)
    y = w.inputs(t, 1)
    assert (x.x.shape[1], x.z.shape[1]) == FEATURES
    assert not np.array_equal(x.x[:12], y.x[:12])
    np.testing.assert_array_equal(x.x[12:], y.x[12:])
    np.testing.assert_array_equal(x.z[5:], y.z[5:])
    t[:, :66].reshape(-1, 3, 2, 11)[:, :, 0] = 192
    z = v.inputs(t, 1)
    np.testing.assert_array_equal(x.x, z.x)
    np.testing.assert_array_equal(x.z, z.z)
    assert np.isfinite(x.normalize(statistics([x])).x).all()


@pytest.mark.parametrize("mode", HEADS)
def test_network_gradient(mode):
    r, t = demo()
    r.x, r.z = r.x.astype(float), r.z.astype(float)
    w = {k: v.astype(float) for k, v in initialize((9, 4)).items()}
    rng = np.random.default_rng(504)
    for k in w:
        w[k] += rng.normal(0, 0.1, w[k].shape)
    loss, g = step(r, w, mode, t)
    assert loss > 0
    h = 1e-5
    for name, value in w.items():
        direction = rng.normal(size=value.shape)

        def shifted(a, key=name, x=value, d=direction):
            return step(r, {**w, key: x + a * d}, mode, t)[0]

        expected = (shifted(h) - shifted(-h)) / (2 * h)
        np.testing.assert_allclose((direction * g[name]).sum(), expected, atol=2e-8, rtol=1e-6)


def test_adam_repetition_and_saved_states():
    data, truth = zip(demo(), demo(3), strict=True)
    records = list(fit(data, truth, "transport", epochs=3))
    assert [r["steps"] for r, _ in records] == [2, 4, 6]
    for (a, w), (b, v) in zip(records, fit(data, truth, "transport", epochs=3), strict=True):
        assert a == b
        for k in w:
            assert w[k].dtype == np.float32
            np.testing.assert_array_equal(w[k], v[k])
    assert not np.array_equal(records[0][1]["hidden"], records[-1][1]["hidden"])
    st = AdamW({"z": np.array([1.0, 2.0])})
    assert st.update({"z": np.array([30.0, -40.0])}, 0.01) == 50
    np.testing.assert_allclose(st.w["z"], [0.9899, 2.0098])
    np.testing.assert_allclose(st.m["z"], [0.3, -0.4])


def test_inference_has_no_effect_from_target_events():
    r, t = demo()
    w = initialize((9, 4))
    x, _, _, _ = forward(r, w)
    assert x.shape == (len(r.x), 4)
    for mode in HEADS:
        _, a, p = score(r, w, mode, limit=10, truth=t)
        _, b, q = score(r, w, mode, limit=10)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(p, q)
    s, _, _ = score(r, w, "independent", False)
    u, _, _ = score(r, w, "independent", True)
    assert np.all(s[:, 1] > u[:, 1])
