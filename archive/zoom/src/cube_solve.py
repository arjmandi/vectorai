"""Convert predicted increments to one consistent scalar field and integrate it."""

import numpy as np

M = 4
N = 2**M
ARC = tuple((s, s | (1 << i)) for s in range(N) for i in range(M) if not s >> i & 1)
ADD = tuple((s, t) for s in range(1, N) for t in range(s + 1, N) if s & t == s)
D = np.array([np.eye(N)[t] - np.eye(N)[s] for s, t in ARC])
ORDER = np.array([s.bit_count() for s in range(N)])
U = np.array([[(-1.0) ** ((s & ~t).bit_count()) / np.sqrt(N) for s in range(N)] for t in range(N)])
R = np.array([0, 15 / 32, 7 / 12, 61 / 96, 2 / 3])


def check(x):
    v = np.asarray(x, dtype=float)
    if v.ndim < 1 or v.shape[-1] != len(ARC) or not np.isfinite(v).all():
        raise ValueError("Check edge field")
    return v


def integrate(g, degree=4, time=np.inf):
    """Solve the forced diffusion in its eigenbasis. Then recover via axis steps."""
    v = check(g)
    if type(degree) is not int or not 0 <= degree <= M or not 0 <= time:
        raise ValueError("Incorrect resolution")
    z = np.zeros(N)
    take = (ORDER > 0) & (ORDER <= degree)
    values = 2 * ORDER[take].astype(float)
    z[take] = -np.expm1(-time * values) / values
    u = ((v @ D @ U) * z) @ U.T
    result = walk(u @ D.T)
    if not np.allclose(result, u - u[..., :1], rtol=0, atol=1e-10):
        raise ArithmeticError("Inconsistent exact integral")
    return result


def walk(g, reverse=False):
    """Integrate each unprojected field in one fixed order."""
    v = check(g)
    acc = np.zeros((*v.shape[:-1], N))
    for t in range(1, N):
        b = t & -t if reverse else 1 << (t.bit_length() - 1)
        s = t ^ b
        acc[..., t] = acc[..., s] + v[..., ARC.index((s, t))]
    return acc


def centered(z):
    return z - z.mean(axis=-1, keepdims=True)


def differences(v):
    return v[..., [t for _, t in ADD]] - v[..., [s for s, _ in ADD]]


def certificate(g, truth):
    """All pairwise perturbations and the exact edge decomposition."""
    v = check(g)
    y = np.asarray(truth, dtype=float)
    if y.shape != (*v.shape[:-1], N) or not np.isfinite(y).all():
        raise ValueError("Unexpected truth table")
    u = integrate(v)
    proj = u @ D.T
    target = y @ D.T

    def square(x):
        return np.sum(x * x, axis=-1)

    error = square(v - target)
    residual = square(v - proj)
    active = square(proj - target)
    if not np.allclose(active + residual, error, atol=1e-10, rtol=1e-10):
        raise ArithmeticError("Orthogonal projection failed")
    delta = u - y
    diff = delta[..., :, None] - delta[..., None, :]
    masks = np.arange(N)
    r = R[ORDER[masks[:, None] ^ masks[None, :]]]
    if np.max(diff**2 - active[..., None, None] * r) > 1e-10:
        raise ArithmeticError("The pairwise bound failed")
    return dict(
        total=error,
        incompatible=residual,
        compatible=active,
        order_gap=np.max(abs(walk(v) - walk(v, True)), axis=-1),
        worst_gap=np.max(abs(diff), axis=(-1, -2)),
        limit=np.sqrt(active * R.max()),
    )
