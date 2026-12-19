from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import softmax

from src.caraway_scope import CUT, END, WIDE, Scope
from src.guten import WIDTHS
from src.kapok_response import KIND, METHODS, Response, hull, starts


@pytest.mark.parametrize("seed", range(3))
def test_rounding(seed):
    rng = np.random.default_rng(seed)
    n = 373
    bits = np.zeros(n, "u1")
    bits[::14] |= END
    bits[::33] |= WIDE
    bits[::7] |= CUT
    bits[-1] = END
    g = Scope.make(bits, "wide")
    raw = np.sort(rng.integers(0, n, (70, 2)), axis=1) + [0, 1]
    bank = SimpleNamespace(
        words=raw[:, None, :], counts=np.ones(len(raw), int), cost=np.ones(len(raw))
    )
    outer = hull(bank, g)
    legal = np.flatnonzero(g.valid)
    for h in (1, 16):
        lo, hi = starts(outer, h)
        for k, w in enumerate(WIDTHS):
            for x in range(-w // h - 1, n // h + 3):
                start = x * h
                use = legal[(legal >= start) & (legal <= start + w)]
                seen = np.zeros(len(raw), bool)
                if len(use) > 1:
                    seen = (use[0] <= raw[:, 0]) & (raw[:, 1] <= use[-1])
                assert np.array_equal(seen, (lo[:, k] <= x) & (x < hi[:, k]))
    low, high = starts(outer, 1)
    cl, ch = starts(outer, 16)
    assert (np.abs((high - low) - 16 * (ch - cl)) < 16).all()


def reference(geometry, logits, label, method):
    grad = np.zeros_like(logits)
    hess = np.zeros_like(logits)
    p = np.zeros_like(logits)
    stats = []
    h = 16 if method == "coarse" else 1
    for a, z in zip(geometry.ptr[:-1], geometry.ptr[1:], strict=True):
        x = logits[a:z]
        y = label[a:z]
        if method == "binary":
            q = 1 / (1 + np.exp(-x))
            grad[a:z] = q - y
            hess[a:z] = q * (1 - q)
            stats.append([-np.log(np.where(y, q, 1 - q)).sum(), 0.0, (1 - q).prod()])
        else:
            f = KIND[method]
            full = softmax(np.r_[x, 0.0])
            q = full[:-1]
            u, v = geometry.outer[a:z].T
            cols = [np.zeros((1, z - a))]
            if f & 1:
                bits = geometry.support[a:z, None] & (1 << np.arange(16))
                cols.append((bits > 0).T.astype(float))
            if f & 2:
                for w in WIDTHS:
                    X = np.arange(-w, 512, h)[:, None]
                    cols.append(((X <= u) & (X + w >= v)) * np.sqrt(h / (3 * w)))
            if f & 4:
                cols.append(np.eye(z - a))
            A = np.vstack(cols)
            target = A @ y
            mu = A @ q
            residual = mu - target
            g = A.T @ residual
            grad[a:z] = q - y + q * (g - q @ g)
            hess[a:z] = q * (1 - q) + q * q * ((A - mu[:, None]) ** 2).sum(0)
            stats.append([-np.log(full) @ np.r_[y, 1 - y.sum()], residual @ residual / 2, full[-1]])
        p[a:z] = q
    return grad, hess, p, stats


@pytest.mark.parametrize("method", METHODS)
def test_posterior(method):
    rng = np.random.default_rng(43019)
    for seed in range(3):
        ptr = np.array([0, 5, 5, 18, 19])
        address = np.sort(rng.integers(0, 480, (ptr[-1], 2)), axis=1) + [0, 1]
        address[:5] = [[1, 49], [1, 49], [8, 56], [0, 1], [0, 500]]
        support = rng.integers(1, 65536, ptr[-1])
        support[0] = support[1] = 65535
        p = Response(ptr, support, address)
        x = rng.normal(size=ptr[-1])
        y = np.zeros_like(x)
        if seed:
            y[[seed, 10, 18]] = 1
        e = p.evaluate(method, x, y)
        for got, want in zip(
            (e.grad, e.hessian, e.prob, e.stats), reference(p, x, y, method), strict=True
        ):
            np.testing.assert_allclose(got, want, rtol=2.0e-11, atol=2.0e-12)
        for j in range(len(x)):
            off = np.zeros_like(x)
            off[j] = 1e-5
            fd = (p.evaluate(method, x + off, y).loss - p.evaluate(method, x - off, y).loss) / 2e-5
            assert np.isclose(e.grad[j], fd, rtol=5.0e-6, atol=1.0e-9)


def test_separated_and_saturated():
    geo = Response(
        np.array([0, 4]),
        np.array([65535, 1, 1, 32768]),
        np.array([[0, 1], [5, 7], [99999990, 99999993], [99999994, 100000000]]),
    )
    x = np.array([-6000.0, -50.0, 3000.0, 3000.0])
    y = np.array([0.0, 0.0, 1.0, 0.0])
    e = geo.evaluate("complete", x, y)
    assert np.isfinite(e.loss) and np.all(e.hessian >= 0)
    assert np.allclose(e.prob, [0, 0, 0.5, 0.5]) and np.allclose(e.grad[:2], 0)
    assert np.isclose(sum(e.grad), 0.0)
    with pytest.raises(ValueError):
        geo.evaluate("complete", x, np.ones(4))
    with pytest.raises(ValueError):
        geo.evaluate("page", np.full(4, np.nan), y)


@pytest.mark.parametrize("names", [("kapok", "harmonic"), ("harmonic", "kapok")])
def test_kapok_and_harmonic_in_one_interpreter(names):
    import subprocess
    import sys
    from pathlib import Path

    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "from src.native import extension\n"
            "for k in sys.argv[1:]: extension(k)\n"
            "x, y = extension('kapok').Solver, extension('harmonic').Solver\n"
            "assert x is not y\n"
            "assert hasattr(x, 'apply') and hasattr(y, 'bounded')\n",
            *names,
        ],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )
