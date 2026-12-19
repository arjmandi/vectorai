"""Separate a reported integration status from actual disagreement on tight requests."""

import numpy as np
from scipy.integrate import quad_vec

from src.patience import field

from .common import write
from .race_clock import book


def revisit(z, w, m, b):
    # Independent formula, sum over the last arrivals. Work in a different
    # shifted time coordinate from the first check. Integrate the denominator
    # and signed derivatives together on explicit short subintervals.
    a = np.exp(-w / b)
    q = -np.expm1(-w / b)
    r = np.exp(z - z.max())
    r /= r[:m].max() + np.dot(q[m:], r[m:])

    def f(x):
        y = r * np.exp(x)
        e = np.exp(-y)
        u = -np.expm1(-y)
        v = a + q * e
        base = np.ones(len(r))
        base[:m] = u[:m]
        base[m:] = v[m:]
        total = 0.0
        g = np.zeros(len(y))
        for i in range(m):
            # Leave out one required arrival factor.
            t = y[i] * e[i] * np.prod(base[:i]) * np.prod(base[i + 1 :])
            total += t
            for j in range(m):
                g[j] += t * ((1 - y[i]) if j == i else y[j] * e[j] / u[j])
        g[m:] = -total * q[m:] * y[m:] * e[m:] / v[m:]
        return np.r_[total, g]

    top = 65.0 - np.log(r[:m].min())
    value, err, info = quad_vec(
        f,
        -70.0,
        top,
        points=np.arange(-69, top, 3.0),
        epsabs=1.0e-145,
        epsrel=1.5e-12,
        norm="max",
        quadrature="gk15",
        full_output=True,
    )
    return value[0], value[1:] / value[0], err, info.neval, info.success


def run():
    rng = np.random.default_rng(34931)
    for _ in range(16):
        rng.uniform(-1, 1, 9)
        rng.integers(1, 700, 9, dtype="i")
    out = []
    for j in range(16):
        for x, w, m in book(j)[0]:
            i = rng.integers(len(x))
            if (j, m) != (12, 2):
                continue
            u, vec, e, n, success = revisit(x[i], w[i], m, 512)
            ref = field(x[i : i + 1], w[i : i + 1], m, 512, 1.0e-12)
            out.append(
                dict(
                    book=j,
                    m=m,
                    index=i,
                    probability=u,
                    internal=e,
                    nodes=n,
                    success=success,
                    relative=abs(u / ref.probability[0] - 1),
                    gradient=abs(vec - ref.gradient[0]).max(),
                )
            )
    print(out)
    write("race_precision_reference", out)


if __name__ == "__main__":
    run()
