"""Bit planes of a signed residual field, with optional outward-rounded radii."""

from dataclasses import dataclass

import numpy as np

from .grove import CELLS, DIM
from .guten import check

DEPTH = 4
BYTES = DIM // 8 + 2


def norm_hi(error):
    """The request path accumulates up to four half scales in double precision."""
    squared = np.square(error, dtype="d").sum(-1)
    check((squared <= 16).all())
    value = np.sqrt(squared)
    nearest = value.astype("f2")
    result = np.where(value == 0, np.float16(0), np.nextafter(nearest, np.float16(np.inf)))
    check((result.astype("d") ** 2 >= squared).all())
    return result


@dataclass(frozen=True)
class Code:
    signs: np.ndarray
    scale: np.ndarray
    bound: np.ndarray

    def audit(self):
        n, k, r, d = self.signs.shape
        check(
            n > 0
            and k == CELLS
            and 1 <= r <= DEPTH
            and d == DIM // 8
            and self.signs.dtype == np.uint8
        )
        check(self.scale.shape == (n, k, r) and self.bound.shape == (n, k, r + 1))
        check(self.scale.dtype == self.bound.dtype == np.float16)
        check(np.isfinite(self.scale).all() and (self.scale >= 0).all())
        check(
            np.isfinite(self.bound).all()
            and (self.bound >= 0).all()
            and (np.diff(self.bound, axis=2) <= 0).all()
        )
        return self

    def bytes(self, depth):
        n, k, r, _ = self.signs.shape
        check(0 <= depth <= r)
        return n * k * depth * BYTES

    def subset(self, indices):
        return Code(*(x[indices] for x in (self.signs, self.scale, self.bound)))


def addition(bits, alpha):
    check(bits.shape[:-1] == alpha.shape and bits.shape[-1] == DIM // 8)
    signs = np.unpackbits(bits, axis=-1, bitorder="little")
    return (2 * signs.astype("i1") - 1) * alpha.astype("d")[..., None]


def decode(code, anchor, depth):
    shape = code.signs.shape
    check(0 <= depth <= shape[-2] and anchor.shape == (*shape[:-3], DIM))
    v = np.broadcast_to(anchor[..., None, :], (*shape[:-2], DIM)).astype("d")
    for j in range(depth):
        v += addition(code.signs[..., j, :], code.scale[..., j])
    return v


def encode(target, anchor, depth=DEPTH):
    """The same index can be truncated to a prefix. All decisions use stored scales."""
    n = len(target)
    check(anchor.shape == (n, DIM) and target.shape == (n, CELLS, DIM) and 1 <= depth <= DEPTH)
    check(
        anchor.dtype == target.dtype == np.float16
        and np.isfinite(target).all()
        and np.isfinite(anchor).all()
    )
    check(
        (np.linalg.norm(target.astype("f"), axis=-1) <= 1.001).all()
        and (np.linalg.norm(anchor.astype("f"), axis=-1) <= 1.001).all()
    )
    signs = np.empty((n, CELLS, depth, DIM // 8), "u1")
    alpha = np.empty((n, CELLS, depth), "f2")
    radius = np.empty((n, CELLS, depth + 1), "f2")
    for a in range(0, n, 192):
        u = slice(a, a + 192)
        rem = target[u].astype("d") - anchor[u, None, :].astype("d")
        radius[u, :, 0] = norm_hi(rem)
        for j in range(depth):
            scale = np.abs(rem).mean(-1).astype("f2")
            bits = np.packbits(rem >= 0, axis=-1, bitorder="little")
            alpha[u, :, j] = scale
            signs[u, :, j] = bits
            rem -= addition(bits, scale)
            radius[u, :, j + 1] = norm_hi(rem)
    return Code(signs, alpha, radius).audit()


def scores(x, q):
    check(x.ndim == 4 and q.shape == (len(x), DIM) and x.shape[-2:] == (CELLS, DIM))
    return np.einsum("nd,nmkd->nmk", q, x, dtype="d")


def survivors(a, r, live):
    check(a.shape == r.shape == live.shape and live.dtype == bool and live.any(-1).all())
    check(np.isfinite(a).all() and np.isfinite(r).all() and (r >= 0).all())
    best = np.where(live, a - r, -np.inf).max(-1, keepdims=True)
    return live & (a + r >= best)


def certificate(target, anchor, q, code):
    """Replay the exact set of cell addresses required by a bound-based search.

    Simulate the policy, verify against all cells and bill each chosen address.
    This diagnostic intentionally computes the comparison oracle separately.
    """
    check(q.shape == (len(target), DIM) and q.dtype == np.float64 and np.isfinite(q).all())
    check((np.linalg.norm(q, axis=1) <= 1.001).all() and target.dtype == anchor.dtype == np.float16)
    actual = scores(target, q)
    reference = actual.argmax(-1)
    selected = np.zeros_like(reference)
    active = np.ones_like(actual, bool)
    prior = decode(code, anchor, 0)
    entries = []
    depth = code.scale.shape[-1]
    normal = np.linalg.norm(q, axis=1)[:, None, None]
    for j in range(depth + 1):
        estimate = scores(prior, q)
        radius = code.bound[..., j].astype("d") * normal + 1e-10
        check((np.abs(actual - estimate) <= radius).all())
        # A decided maximum need not be inspected by the policy in any later stage.
        need = active.sum(-1, keepdims=True) > 1
        bought = active & need
        possible = survivors(estimate, radius, active)
        check(np.take_along_axis(possible, reference[..., None], axis=-1).all())
        active = np.where(need, possible, active)
        done = active.sum(-1, keepdims=True) == 1
        definite = active & done
        check(np.array_equal(definite.sum(-1), done[..., 0]))
        selected = np.where(done[..., 0], active.argmax(-1), selected)
        diff = estimate - actual
        vecerr = ((prior - target.astype("d")) ** 2).sum(-1)
        entries.append(
            dict(
                plane=j,
                cores=reference.size,
                cells=actual.size,
                correct=int((estimate.argmax(-1) == reference).sum()),
                alive=int((active & ~done).sum()),
                settled=int(done.sum()),
                bounds=int(bought.sum()),
                read=int(bought.sum()) if j else 0,
                squared=float((diff**2).sum()),
                absolute=float(np.abs(diff).sum()),
                max_error=float(np.abs(diff).max()),
                vector_squared=float(vecerr.sum()),
                max_vector=float(np.sqrt(vecerr.max())),
            )
        )
        if j < depth:
            prior += addition(code.signs[..., j, :], code.scale[..., j])
    # Exact fallback buys every cell left in an undecided core.
    selected = np.where(done[..., 0], selected, np.where(active, actual, -np.inf).argmax(-1))
    check(np.array_equal(selected, reference))
    return entries
