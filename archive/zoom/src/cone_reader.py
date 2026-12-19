"""Price every initial direction, then refine only when more than one can win."""

import numpy as np

from .bend import DIM, RANK
from .bend_reader import matrix
from .cone import MATRIX
from .native import extension
from .portrait import ensure


def project(z, rec):
    return z.astype("f") @ rec.basis[: rec.k].reshape(-1, DIM).T


def point(t, z, rec, audit=False):
    return extension("cone").point(
        rec.k, rec.p, t, z, rec.basis, rec.control, rec.panel, project(z, rec), audit
    )


def matrix11(t, z, unit):
    ensure(unit.shape[1:] == (11, DIM))
    return extension("cone").matrix(t, z.astype("f") @ unit.reshape(-1, DIM).T)


def bend(t, z, original):
    live, bill, scores = extension("bend").point(t, z, *original, True)
    c = live.sum(1)
    w = np.where(live, scores, -np.inf).argmax(1)
    return np.column_stack((np.where(c == 1, w, -1), bill[:, 1], c, bill[:, 0]))


def controls(curve, unit):
    return dict(
        matrix=lambda t, z: matrix(t, z, unit).argmax(1),
        compiled=lambda t, z: matrix11(t, z, unit),
        bend=lambda t, z: bend(t, z, curve),
    )


def check(t, z, rec, raw):
    """Test every interval, including those for options discarded without a second pass."""
    ensure(t.shape == (len(z),) and raw.shape == (len(z), rec.n))
    answer, rows = point(t, z, rec, True)
    ensure(np.array_equal(answer, point(t, z, rec)))
    lower, upper, after, cap = rows.transpose(2, 0, 1)
    ensure(
        np.all((-1 <= lower) & (lower <= after) & (after <= cap) & (cap <= upper) & (upper <= 1))
    )
    first = upper >= lower.max(1, keepdims=True)
    alive = cap >= after.max(1, keepdims=True)
    hit = alive.sum(1) == 1
    winner = np.where(hit, alive.argmax(1), -1)
    c = first.sum(1)
    expected = np.stack([winner, c, alive.sum(1), rec.k * rec.n + RANK * c * (c > 1)], axis=1)
    ensure(np.array_equal(answer, expected) and np.all(alive <= first))
    oracle = raw.argmax(1)
    target = np.arange(len(t)), oracle
    rounding = abs(project(z, rec) - z @ rec.basis[: rec.k].reshape(-1, DIM).astype(float).T).max(1)
    ensure(np.all(rounding <= MATRIX))
    return answer, dict(
        first_loss=~first[target],
        final_loss=~alive[target],
        excess=np.maximum(0.0, np.maximum(after - raw, raw - cap)).max(1),
        first_width=(upper - lower).mean(1),
        final_width=(cap - after).mean(1),
        product_error=rounding,
        product_paid=np.full(len(z), MATRIX),
    )
