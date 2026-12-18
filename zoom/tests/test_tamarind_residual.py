from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix

from src.tamarind_residual import (
    CONFIGS,
    NAMES,
    Fit,
    distribution,
    features,
    fit_loop,
    logits,
    loss_grad,
    supervision,
    whitening,
)


def test_matrix_gradient_and_convexity():
    r = np.random.default_rng(42)
    x, d, w = r.normal(size=(11, 6)), r.normal(size=(8, 6)), r.normal(size=(6, 6))
    v = r.normal(size=w.shape)
    lex = r.normal(size=(11, 8))
    t = distribution(r.normal(size=lex.shape))
    for b in (0.0, 0.6):

        def f(a, b=b):
            return loss_grad(x, d, w + a * v, b, lex, t)

        c, g = f(0)
        h = 1e-5
        observed = (f(h)[0] - f(-h)[0]) / (2 * h)
        assert np.isclose(observed, (g * v).sum(), atol=1e-7, rtol=1e-7)
        assert c <= (f(-1)[0] + f(1)[0]) / 2


def test_whiten_joint_and_block_independence():
    r = np.random.default_rng(142)
    a, b = [r.normal(size=(2, n, 6)) for n in (33, 21)]
    result = whitening([[a[:, :11], a[:, 11:]], [b]])
    second = whitening([[a], [b]], block=5)
    assert np.allclose(result["inverse"], second["inverse"])
    q, d = features(a, result, 0), features(b, result, 1)
    assert np.allclose(features(a[:, :2], result, 0), q[:2])
    s = list(logits(q, d, np.eye(12), np.zeros((33, 21))))
    assert len(set(NAMES)) == 228 and len(s) == 6
    assert np.array_equal(s[0], s[1]) and np.allclose(s[2], s[-1])


def test_conditional_teacher_and_refit():
    r = np.random.default_rng(202612)
    n, m = 22, 15
    a, b = r.normal(size=(n, 4)).astype("f"), r.normal(size=(m, 4)).astype("f")
    y = r.integers(0, m, n)
    lex = r.normal(size=(n, m)).astype("f")
    for p in (0, 0.6):
        terms = [supervision(y, a, b, lex, Fit("idf", p, k)) for k in ("human", "teacher", "blend")]
        assert np.allclose(terms[0].argmax(1), y)
        assert np.allclose(terms[0] + terms[1], 2 * terms[2])
    src = SimpleNamespace(x=a, d=b, tq=a, td=b, lex=csr_matrix(lex), y=y)
    for plan in CONFIGS[:6]:
        f = list(fit_loop(plan, [src], 2))
        g = list(fit_loop(plan, [src], 2))
        assert np.array_equal(f[-1][1], g[-1][1]) and f[-1][2] == g[-1][2]
        assert np.isfinite(f[-1][2]["loss"]) and f[-1][2]["steps"] == 2
