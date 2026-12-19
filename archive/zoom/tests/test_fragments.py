import numpy as np
import pytest

from src.fragment_response import contrast, focus, order_effect, planes, response
from src.fragments import decode, passage, quantize, question, windows


@pytest.mark.parametrize("seed", range(77))
def test_spans(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(1, 980)
    terms = rng.choice(["and", "if", "there", "end!", "today.", "This", "who", "the", "last,"], n)
    text = " ".join(terms)
    cuts = passage(text)
    assert cuts[0][0] == 0 and cuts[-1][1] == n and max(b - a for a, b in cuts) <= 40
    assert all(0 <= a < b <= n for a, b in cuts)
    assert sum(b - a for a, b in cuts) == n and all(
        u[1] == v[0] for u, v in zip(cuts[:-1], cuts[1:], strict=True)
    )
    parts = question(text)
    assert 1 <= len(parts) <= 8 and all(0 <= a < b <= n for a, b in parts)
    ptr, ends, items = windows([text, "Test"])
    assert ptr[-1] == len(items) and len(ends) == len(cuts) + 1
    assert " ".join(items[:-1]) == text


@pytest.mark.parametrize("seed", range(47))
def test_rates(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(6, 32))
    ptr = np.array([0, 8, 14, 25, 26, 32])
    x[:, 14:25] = 0.0
    beta = 12.0
    base, high = response(x, ptr)
    a, b, c = focus(x, ptr, beta)
    assert np.all((base <= c + 1e-10) & (c <= a + 1e-10) & (a <= high + 1e-10))
    for j, (left, right) in enumerate(zip(ptr[:-1], ptr[1:], strict=True)):
        y = x[:, left:right]
        p = np.exp(y * beta)
        assert np.allclose(c[:, j], np.log(p.mean(1)) / beta)
        p /= p.sum(1, keepdims=True)
        assert np.allclose(a[:, j], (p * y).sum(1))
        assert np.allclose(b[:, j], (p * (y - a[:, j, None]) ** 2).sum(1))
    h = 1e-5
    assert (
        np.max(abs((focus(x, ptr, beta + h)[0] - focus(x, ptr, beta - h)[0]) / (2 * h) - b)) < 1e-7
    )
    z = rng.normal(size=(6, 5))
    assert np.max(abs(contrast(z[1:], z[0]) @ z[0])) < 1e-7
    results, scores = planes(z[0], z[1:], x, ptr, np.arange(5))
    assert scores.shape == (5,) and all(
        len(v) == 5 and np.isfinite(v).all() for v in results.values()
    )
    v = rng.integers(-127, 127, size=(5, 32, 4))
    assert order_effect(v, z[0]).shape == (5, 33)


@pytest.mark.parametrize("seed", range(19))
def test_error(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(35, 384)).astype("f")
    x[0] = 0
    code, scale, radius = quantize(x)
    y = decode(code, scale)
    assert np.all(np.linalg.norm(x.astype("d") - y, axis=1) <= radius)
    q = rng.normal(size=384)
    assert np.all(abs(x @ q - y @ q) <= np.linalg.norm(q) * radius.astype("d"))
