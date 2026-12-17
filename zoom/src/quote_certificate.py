"""Independent arithmetic checks of a parallel elimination for positive paths."""

import numpy as np

from .beacon import require
from .feather import residual, solve

LENGTHS = (1, 2, 3, 7, 17, 31, 32, 33, 63, 64, 65, 123, 128, 255, 256, 257, 381, 384, 511, 512)


def problems():
    rng = np.random.default_rng(945201)
    for length in LENGTHS:
        v = (4, length, 4)
        m = rng.uniform(0.1, 10, v).astype("f")
        edge = (rng.random(v) * np.array([1.0, 9.0, 64.0, 512.0])).astype("f")
        u = rng.normal(size=(*v, 12)).astype("f")
        m[1] = 0.1
        edge[1] = 512
        m[2] = rng.uniform(0.1, 0.2, m[2].shape)
        edge[2, ::9] = 0.0
        u[3] = 3.0
        edge[-1, ::11, 0] = 0
        edge[:, -1] = 0.0
        yield m, edge, u


def parallel(m, c, u):
    """Vectorized reference with the threadgroup's power-of-two padding and operation order."""
    n, t, g = m.shape
    width = max(32, 1 << (t - 1).bit_length())
    require(
        m.shape == c.shape
        and min(n, t, g) > 0
        and u.shape[:3] == m.shape
        and (m > 0).all()
        and (c >= 0).all()
        and not c[:, -1].any()
        and m.dtype == c.dtype == u.dtype == np.float32,
        "Invalid path",
    )
    mass = np.ones((n, width, g), "f")
    mass[:, :t] = m
    right = np.zeros_like(mass)
    right[:, :t] = c
    left = np.zeros_like(mass)
    left[:, 1:] = right[:, :-1]
    f = np.zeros((*mass.shape, u.shape[-1]), "f")
    f[:, :t] = m[..., None] * u
    step = 1
    while step < width:
        even = np.arange(0, width, 2 * step)
        odd = even + step
        denom = mass[:, odd] + left[:, odd] + right[:, odd]
        r = right[:, even] / denom
        mass[:, even] += r * mass[:, odd]
        f[:, even] += r[..., None] * f[:, odd]
        right[:, even] = r * right[:, odd]
        a = even[1:]
        b = odd[:-1]
        lft = left[:, a] / denom[:, :-1]
        mass[:, a] += lft * mass[:, b]
        f[:, a] += lft[..., None] * f[:, b]
        left[:, a] = lft * left[:, b]
        inv = 1.0 / denom
        f[:, odd] *= inv[..., None]
        left[:, odd] *= inv
        right[:, odd] *= inv
        step *= 2
    f[:, 0] /= mass[:, 0, :, None]
    while step > 1:
        step //= 2
        odd = np.arange(step, width, 2 * step)
        f[:, odd] += left[:, odd, :, None] * f[:, odd - step]
        f[:, odd[:-1]] += right[:, odd[:-1], :, None] * f[:, odd[:-1] + step]
    return f[:, :t]


def diagnostic(solvers):
    for m, c, u in problems():
        args = [x.astype(float) for x in (m, c, u)]
        expected = solve(*args)
        for name, method in solvers.items():
            z = method(m, c, u).astype(float)
            require(z.shape == expected.shape and np.isfinite(z).all(), "Wrong solve")
            err = np.max(abs(z - expected), axis=1)
            upper = np.max(abs(residual(*args, z)) / args[0][..., None], axis=1)
            require(np.all(err <= upper + 1e-10) and err.max() <= 5e-4, "Inaccurate path")
            yield dict(
                method=name,
                length=m.shape[1],
                paths=len(m) * m.shape[2] * u.shape[-1],
                error=float(err.max()),
                residual=float(upper.max()),
                constant=float(abs(z[-1] - 3).max()),
            )
