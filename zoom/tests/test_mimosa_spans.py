from math import exp, log, sqrt, tanh

import numpy as np
import pytest

from src.mimosa_spans import EMPTY, MODES, independent, joint


def example(width=5):
    ptr = np.array([0, 3, 10, 11, 19, 21, 22])
    rng = np.random.default_rng(3492 + width)
    x = rng.standard_normal((ptr[-1], 4))
    bias = rng.standard_normal(6)
    lens = rng.standard_normal(width)
    marks = np.array([[0, 1, 3], [1, 9, 10], [4, 19, 20], [4, 19, 21], [5, 21, 22]])
    return x, ptr, bias, lens, marks


def score(mode, x, i, a, b, bias, lens):
    n = b - a
    s = x[a, 0] + x[b - 1, 1] + bias[i] + lens[n - 1]
    u = sum(x[a:b, 2])
    if mode == "conditioned":
        s += tanh(log(n / 24)) * (x[a, 2] + x[b - 1, 3])
    if mode == "average":
        s += u / n
    if mode == "halves":
        s += (u + sum(np.sign(2 * j + 1 - a - b) * x[j, 3] for j in range(a, b))) / n
    if mode == "additive":
        s += u / 24
    if mode == "scaled":
        s += u / sqrt(24 * n)
    if mode == "transport":
        # Exact integral of (2t-a-b)/n on each unit cell using the two boundaries.
        v = sum(
            (j + 1 - (a + b) / 2) ** 2 * x[j, 3] - (j - (a + b) / 2) ** 2 * x[j, 3]
            for j in range(a, b)
        )
        s += (u + v / n) / sqrt(24 * n)
    return s


def oracle(mode, x, ptr, bias, lens, marks):
    summary, rows = [], []
    mass = np.zeros(len(bias))
    for k in range(0, len(bias), 2):
        terms = {
            (i, a, b): score(mode, x, i, a, b, bias, lens)
            for i in [k, k + 1]
            for a in range(ptr[i], ptr[i + 1])
            for b in range(a + 1, min(ptr[i + 1], a + len(lens)) + 1)
        }
        z = 1 + sum(exp(s) for s in terms.values())
        truth = [terms[tuple(m)] for m in marks if m[0] in [k, k + 1]]
        loss = log(z) - (np.mean(truth) if truth else 0)
        summary.append([len(terms), log(z), 1 / z, loss, len(truth), 1 - 1 / z])
        order = sorted(terms, key=lambda a: -terms[a])
        rows.append([[*t, terms[t], exp(terms[t]) / z] for t in order])
        for (i, _, _), s in terms.items():
            mass[i] += exp(s) / z
    return np.array(summary), rows, mass


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("width", (2, 5, 224))
def test_all_intervals_and_normalizer(mode, width):
    x, p, b, lengths, m = example(width)
    summary, rows, mass = oracle(mode, x, p, b, lengths, m)
    s, v, t, *grads = joint(x, p, b, lengths, 2, mode, m, limit=90)
    np.testing.assert_allclose(s, summary, atol=1e-12)
    np.testing.assert_allclose(v, mass, atol=1e-12)
    for exact, row in zip(rows, t, strict=True):
        np.testing.assert_allclose(row[: len(exact)], exact, atol=1e-12)
        assert np.all(row[len(exact) :] == -1)
    # Retaining candidates must never change the normalizer.
    u, r, w, *empty = joint(x, p, b, lengths, 2, mode, limit=4)
    np.testing.assert_allclose(u[:, :3], s[:, :3])
    np.testing.assert_allclose(r, mass)
    np.testing.assert_allclose(w, t[:, :4])
    np.testing.assert_allclose(u[:, 5], w[:, :, -1].sum(1))
    assert all(not a.any() for a in empty)
    assert all(np.isfinite(a).all() for a in grads)


@pytest.mark.parametrize("mode", (*MODES, "independent"))
def test_derivative_of_every_parameter(mode):
    x, p, b, lengths, m = example()

    def loss():
        if mode == "independent":
            return independent(x, p, b, 2, m)[0].sum()
        # Independent slow implementation, including each marked score.
        return oracle(mode, x, p, b, lengths, m)[0][:, 3].sum()

    if mode == "independent":
        deriv = independent(x, p, b, 2, m)[1:]
    else:
        deriv = joint(x, p, b, lengths, 2, mode, m)[3:]
    eps = 2e-5
    for data, d in zip([x, b, lengths][: len(deriv)], deriv, strict=True):
        approx = np.zeros_like(data)
        for t in np.ndindex(data.shape):
            old = data[t]
            data[t] = old + eps
            plus = loss()
            data[t] = old - eps
            minus = loss()
            data[t] = old
            approx[t] = (plus - minus) / (2 * eps)
        np.testing.assert_allclose(approx, d, atol=1e-8, rtol=1e-7)


def test_ties_empty_and_extreme_logits():
    x, p, b, lengths, m = example()
    x[:] = b[:] = lengths[:] = 0
    s, v, t, *_ = joint(x, p, b, lengths, 2, "transport", EMPTY, 4)
    assert list(map(tuple, t[0, :, 1:3])) == [(0, 1), (0, 2), (0, 3), (1, 2)]
    np.testing.assert_allclose(s[:, 3], np.log(1 + s[:, 0]))
    x[:, 0] = 900
    s, v, t, *g = joint(x, p, b, lengths, 2, "scaled", m)
    assert np.isfinite(s).all() and s[1, 3] > 900
    np.testing.assert_allclose(v.reshape(-1, 2).sum(1), 1)
    assert all(np.isfinite(o).all() for o in g)


def test_bad_marks_and_shapes():
    x, p, b, lengths, m = example()
    for marks in ([[0, 0, 4]], [[1, 3, 10]], [[-1, 1, 2]], [[6, 21, 22]], [[0, 1.1, 2]]):
        with pytest.raises(ValueError):
            joint(x, p, b, lengths, 2, "transport", marks)
    with pytest.raises(ValueError):
        independent(x, p, b, 2, [[1, 2, 4]])
    with pytest.raises(ValueError):
        joint(x, p, b, lengths, 4, "transport")
    with pytest.raises(ValueError):
        joint(x, p, b, lengths, 2, "transport", m, limit=65537)
    x[0, -1] = np.nan
    with pytest.raises(ValueError):
        joint(x, p, b, lengths, 2, "transport")
