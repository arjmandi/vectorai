"""Independent high-precision identities and adaptive Gauss-Kronrod check."""

import itertools
from time import perf_counter as clock

import numpy as np
from mpmath import mp
from scipy.integrate import quad_vec

from .common import write
from .race_clock import book, evaluate


def formula(z, w, m, b):
    # Signed inclusion-exclusion, one exact integral for every combination
    # of the other positive survival functions and negative clocks.
    r = [mp.exp(mp.mpf(float(x))) for x in z]
    a = [mp.exp(-mp.mpf(int(c)) / b) for c in w]
    n = len(z)
    prob = mp.mpf(0)
    g = [mp.mpf(0)] * n
    for i in range(m):
        complement = [j for j in range(n) if j != i]
        for bits in itertools.product((0, 1), repeat=n - 1):
            use = [i]
            factor = mp.mpf(1)
            for j, active in zip(complement, bits, strict=True):
                if active:
                    use.append(j)
                if j < m:
                    factor *= (-1) ** active
                else:
                    factor *= 1 - a[j] if active else a[j]
            den = sum(r[j] for j in use)
            term = factor * r[i] / den
            prob += term
            g[i] += term
            for j in use:
                g[j] -= term * r[j] / den
    return float(prob), np.array([float(x / prob) for x in g])


def populous(count, m, shift, c, b):
    # All positive rates are exp(shift) and all negative rates are one.
    q = 1 - mp.exp(-mp.mpf(c) / b)
    rho = mp.exp(-mp.mpf(shift))
    if count < 1000:
        start, stop = 0, count
    else:
        radius = mp.ceil(mp.sqrt(count * mp.mpf(130)))
        start = max(0, int(mp.floor(q * count - radius)))
        stop = min(count, int(mp.ceil(q * count + radius)))
    p = mp.binomial(count, start) * q**start * (1 - q) ** (count - start)
    s = mp.mpf(0)
    d = mp.mpf(0)
    for k in range(start, stop + 1):
        a = k * rho
        v = p
        g = mp.mpf(0)
        for i in range(1, m + 1):
            v *= i / (i + a)
            g -= a / (i + a)
        s += v
        d += g * v
        p = p * (count - k) * q / ((k + 1) * (1 - q))
    return float(s), np.r_[np.full(m, float(-d / (m * s))), np.full(count, float(d / (count * s)))]


def integrate(z, w, m, b):
    rate = np.exp(z - z.max())
    a = np.exp(-w / b)
    q = -np.expm1(-w / b)

    def visit(x):
        y = np.exp(x) * rate
        u = -np.expm1(-y[:m])
        e = np.exp(-y)
        t = y[:m] * e[:m] / u
        den = (a + q * e)[m:]
        mass = np.prod(u) * np.prod(den)
        s = t.sum()
        v = np.empty(len(y) + 1)
        v[0] = s
        v[1 : m + 1] = t * (1 - y[:m] + s - t)
        v[m + 1 :] = -s * (q * e * y)[m:] / den
        return mass * v

    p, err, info = quad_vec(
        visit,
        -60,
        60 - z.min() + z.max(),
        epsabs=1e-170,
        epsrel=5.0e-13,
        norm="max",
        quadrature="gk21",
        full_output=True,
    )
    return p[0], p[1:] / p[0], err, info.neval, info.success


def readout(x, c, m, b, value, g, case, ix, seconds, extra=np.nan, points=0, ok=True):
    rows = []
    for tol in (1e-3, 1e-6, 1e-9, 1e-11):
        for method in ("full", "shared", "adaptive", "mean", "fixed2", "fixed5"):
            start = clock()
            pred = evaluate(x[None, :], c[None, :], m, b, tol, method)
            elapsed = clock() - start
            err = abs(pred.probability[0] / value - 1.0)
            diff = abs(pred.gradient[0] - g).max()
            rows.append(
                dict(
                    case=case,
                    ix=ix,
                    n=len(x),
                    m=m,
                    b=b,
                    prob=value,
                    reference=seconds,
                    estimator=extra,
                    evals=points,
                    converged=int(ok),
                    tol=tol,
                    method=method,
                    degree=int(pred.degree[0]),
                    nodes=int(pred.nodes[0]),
                    relative=err,
                    gradient=diff,
                    passed=int(err <= tol and diff <= tol),
                    seconds=elapsed,
                )
            )
    return rows


def main():
    rows = []
    evaluate(np.ones((1, 5)), np.ones((1, 5), "i"), 3, 512.0, 1e-7, "adaptive")
    mp.dps = 160
    rng = np.random.default_rng(34931)
    for i in range(16):
        m = i % 4 + 1
        z = rng.uniform(-1, 1, 9) * [0.0, 3.0, 15.0, 36.0][i // 4]
        w = rng.integers(1, 700, 9, dtype="i")
        b = (16, 96, 512, 8192)[(m + i // 4) % 4]
        t = clock()
        p, g = formula(z, w, m, b)
        elapsed = clock() - t
        rows.extend(readout(z, w, m, b, p, g, "inclusion", i, elapsed))
    write("race_precision", rows)
    print("small", len(rows), flush=True)
    mp.dps = 85
    for j in range(16):
        groups, _ = book(j)
        for z, w, m in groups:
            loc = rng.integers(len(z))
            t = clock()
            p, g, err, count, ok = integrate(z[loc], w[loc], m, 512.0)
            elapsed = clock() - t
            rows.extend(
                readout(z[loc], w[loc], m, 512.0, p, g, "kronrod", j, elapsed, err, count, ok)
            )
    write("race_precision", rows)
    print("shelf", len(rows), flush=True)
    for i, (n, m, u, c, b) in enumerate(
        [
            (512, 1, 0, 500, 512),
            (5000, 2, 5, 40, 256),
            (1048576, 3, 0, 180, 512),
            (1048576, 4, -12, 110, 256),
            (1048576, 1, 14, 230, 1024),
            (1048576, 4, 0, 30, 1024),
        ]
    ):
        z = np.r_[np.full(m, float(u)), np.zeros(n - m)]
        w = np.full(n, c, "i")
        t = clock()
        p, g = populous(n - m, m, u, c, b)
        elapsed = clock() - t
        rows.extend(readout(z, w, m, b, p, g, "symmetric", i, elapsed))
        write("race_precision", rows)
        print("large", i, p, elapsed, flush=True)


if __name__ == "__main__":
    main()
