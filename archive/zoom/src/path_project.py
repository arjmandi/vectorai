"""Fully corrective projection for difficult path certificates."""

import numpy as np

from .passage_paths import inspect
from .path_certificate import check


def project(basis, amount, scale):
    """Descend to the closest affine combination. Drop a vertex at each barrier.

    scale is 1/sqrt(c). Use a least-squares solve on differences in the scaled
    ambient space, avoiding squared condition numbers in a Gram system. Choosing
    a larger positive pivot keeps the feasible coefficient rule well-defined.
    """
    basis = np.asarray(basis, "d")
    a = np.asarray(amount, "d")
    if (
        basis.ndim != 2
        or len(basis) == 0
        or a.shape != (len(basis),)
        or np.any(a < 0)
        or not np.isclose(a.sum(), 1, atol=1e-10, rtol=0)
        or not np.isfinite(basis).all()
        or scale.shape != (basis.shape[1],)
        or not np.isfinite(scale).all()
        or np.any(scale <= 0)
    ):
        raise ValueError("Check feasible mixture")
    limit = len(a)
    for count in range(1, limit + 1):
        if len(a) == 1:
            return basis, np.ones(1), count - 1
        pivot = int(a.argmax())
        if pivot:
            ids = np.arange(len(a))
            ids[0], ids[pivot] = pivot, 0
            basis, a = basis[ids], a[ids]
        d = (basis[1:] - basis[0]) * scale
        beta = np.linalg.lstsq(d.T, -basis[0] * scale, rcond=2.0e-13)[0]
        dest = np.r_[1.0 - beta.sum(), beta]
        if dest.min() >= -1e-14:
            keep = dest > 0
            moved = dest[keep]
            return basis[keep], moved / moved.sum(), count
        left = np.flatnonzero(dest < 0)
        ratios = a[left] / (a[left] - dest[left])
        i = ratios.argmin()
        amount = ratios[i]
        a = np.maximum(0, (1.0 - amount) * a + amount * dest)
        a[left[i]] = 0.0
        keep = a > 0
        a = a[keep] / a[keep].sum()
        basis = basis[keep]
    raise ArithmeticError("Each negative affine step must remove a vertex")


def corrective(law, cost, tolerance=0.001, steps=128):
    c = np.asarray(cost, "d")
    if (
        c.shape != (law.n,)
        or np.any(c <= 0)
        or not np.isfinite(c).all()
        or not 0 <= tolerance <= 1
        or steps < 0
    ):
        raise ValueError("Check pricing target")
    basis = law.share[None, :].copy()
    a = np.ones(1)
    scale = 1.0 / np.sqrt(c)
    last = np.inf
    moves = 0
    peak = 1
    for it in range(steps + 1):
        x = a @ basis
        state, y = inspect(law, x, c, 1.0, it)
        proof = check(state, c)
        upper = x @ state.slope
        if upper > last * (1 + 1e-10) + 1e-13:
            raise ArithmeticError("Nonmonotone projection")
        last = upper
        yield proof, moves, peak, upper
        if it == steps or proof.maximum <= tolerance or state.gap <= 1e-15 * np.max(state.slope):
            return
        d = y - x
        alpha = min(1.0, state.gap / (d @ (d / c)))
        trial = np.vstack((basis, y))
        peak = max(peak, len(trial))
        basis, a, used = project(trial, np.r_[(1.0 - alpha) * a, alpha], scale)
        moves += used
