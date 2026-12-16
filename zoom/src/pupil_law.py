"""Transfer a distribution of legal interval sets for arbitrary count mixtures."""

from dataclasses import dataclass

import numpy as np

from .native import extension

MODES = ("hard", "posterior", "guard")
SOFT = 0.5
MIXED = 0.5


@dataclass(frozen=True)
class Law:
    z: np.ndarray
    means: np.ndarray
    entropy: np.ndarray
    score: np.ndarray

    @classmethod
    def from_scores(cls, values):
        x = np.ascontiguousarray(values, dtype="d")
        if x.ndim != 2 or x.shape[1] != 2 or not len(x) or not np.isfinite(x).all():
            raise ValueError("Check endpoint scores")
        z, m = extension("pupil").moments(x)
        use = np.arange(4) <= len(x)
        ent = np.where(use, z, 0.0) - np.einsum("icd,id->c", m, x)
        if (
            not np.array_equal(np.isfinite(z), use)
            or not np.isfinite(m).all()
            or not np.isfinite(ent).all()
            or np.any(ent < -1e-6)
            or np.any(m < 0)
            or np.any(m > 1)
        ):
            raise ArithmeticError("Invalid path distribution")
        total = m.sum(0)
        if (
            not np.allclose(total[:, 0], total[:, 1], rtol=1.0e-7, atol=1.0e-8)
            or not np.allclose(total[: min(3, len(x) + 1), 0], np.arange(min(3, len(x) + 1)))
            or (use[3] and total[3, 0] < 3.0 - 1e-7)
        ):
            raise ArithmeticError("Inconsistent opening and closing totals")
        return cls(z, m, np.maximum(0.0, ent), x)

    def prior(self, head):
        """Fourth-pass count teacher, calibrated on the earlier training reserve."""
        h = np.asarray(head, float)
        if h.shape != (4,) or not np.isfinite(h).all():
            raise ValueError("Check count scores")
        z = 0.25 * self.z + 0.5 * h
        z[0] += np.log(2.0)
        p = np.exp(z - z.max())
        return p / p.sum()

    def divergence(self, second):
        if self.score.shape != second.score.shape:
            raise ValueError("Different token coordinates")
        use = np.isfinite(self.z)
        v = (
            np.where(use, second.z, 0.0)
            - np.einsum("icd,id->c", self.means, second.score)
            - self.entropy
        )
        if not np.isfinite(v).all() or np.min(v) < -1e-6:
            raise ArithmeticError("Negative path divergence")
        return np.maximum(v, 0.0)


def components(scores, head, valid, marked, count, teacher, kind):
    """Three hard losses, three teacher terms and worst class divergence."""
    import mlx.core as mx

    from .tally_law import IMPOSSIBLE, gather, partitions

    if kind not in MODES or (teacher is None) != (kind == "hard"):
        raise ValueError("Teacher required only for the two soft targets")
    n, m = valid.shape
    if (
        scores.shape != (n, m, 2)
        or head.shape != (n, 4)
        or marked.shape != scores.shape
        or count.shape != (n,)
    ):
        raise ValueError("Wrong scores or labels")
    feasible = mx.arange(4)[None, :] <= valid.sum(1)[:, None]
    x = scores.astype(mx.float32)
    z = partitions(x, valid)
    h = mx.where(feasible, head.astype(mx.float32), IMPOSSIBLE)
    c = mx.minimum(count, 3)
    gold = (marked * x).sum((1, 2))
    joint = mx.logsumexp(z, axis=1)
    head_z = mx.logsumexp(h, axis=1)
    base = (joint - gold, gather(z, c) - gold, head_z - gather(h, c))
    factor = 0.5 * mx.rsqrt(mx.maximum(count, 1).astype(mx.float32))
    value = factor * (base[0] + base[1]) + base[2]
    if teacher is None:
        zero = mx.zeros_like(value)
        return value, mx.stack((*base, zero, zero, zero, zero), -1)
    means, prior, entropy = teacher
    if means.shape != (n, m, 4, 2) or prior.shape != (n, 4) or entropy.shape != (n, 4):
        raise ValueError("Teacher must share the source-word coordinates")
    hit = (means * x[:, :, None, :]).sum((1, 3))
    kl = mx.where(feasible, z - hit - entropy, 0.0)
    marginal = joint - (prior * hit).sum(1)
    expected = (prior * kl).sum(1)
    worst = kl.max(1)
    ce = head_z - (prior * h).sum(1)
    local = expected if kind == "posterior" else (1 - MIXED) * expected + MIXED * worst
    distill = factor * (marginal + local) + ce
    return (1 - SOFT) * value + SOFT * distill, mx.stack((*base, marginal, expected, ce, worst), -1)
