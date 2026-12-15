"""Independent references, whole-book contrasts and a source-identification diagnostic."""

import math
from dataclasses import dataclass

import numpy as np

from .rays_data import PROBES


@dataclass(frozen=True)
class Observed:
    y: np.ndarray
    z: np.ndarray


def trajectory(q, m, block=24):
    """Reuse the dot products and the generating exponential along each fixed ray."""
    if (
        q.ndim != 2
        or len(q) == 0
        or m.k.shape[1] != q.shape[1]
        or block < 1
        or np.any(m.b != 0)
        or not np.isfinite(q).all()
        or PROBES != (0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5)
    ):
        raise ValueError("Check ray and source")
    results = {t: Observed(np.empty((len(q), m.v.shape[1])), np.empty(len(q))) for t in PROBES}
    k = m.k.astype(float, copy=False)
    v = m.v.astype(float, copy=False)
    for i in range(0, len(q), block):
        idx = slice(i, i + block)
        x = np.asarray(q[idx], dtype=float) @ k.T
        x *= 1 / math.sqrt(q.shape[1])
        high = x.max(axis=1)
        x -= high[:, None]
        x *= 0.25
        np.exp(x, out=x)
        half = x * x
        mass = np.empty_like(x)
        for t in PROBES:
            # Positive powers 2,4,5,6,7,8,10 of exp((logit-max)/4).
            if t == 0.5:
                mass[:] = half
            elif t in (1.0, 2.5):
                mass *= half
            else:
                mass *= x
            denom = mass.sum(axis=1)
            results[t].y[idx] = (mass @ v) / denom[:, None]
            results[t].z[idx] = t * high + np.log(denom)
    if any(not np.isfinite(o.y).all() or not np.isfinite(o.z).all() for o in results.values()):
        raise ArithmeticError("Nonfinite teacher")
    return results


class Evaluate:
    """Group identical matrices, including multiple final values on the same trained keys."""

    def __init__(self, memory):
        self.size = len(memory)
        self.names = list(memory)
        if not memory:
            raise ValueError("Empty service menu")
        groups = {}
        for i, m in enumerate(memory.values()):
            key = (m.k.shape, m.k.tobytes(), m.b.tobytes())
            group = groups.setdefault(key, (m.k.astype(float), m.b.astype(float), {}))
            value = group[2].setdefault(m.v.tobytes(), (m.v.astype(float), []))
            value[1].append(i)
        self.groups = list(groups.values())
        self.dim = next(iter(memory.values())).v.shape[1]

    def read(self, q):
        y = np.empty((self.size, len(q), self.dim))
        z = np.empty((self.size, len(q)))
        q = q.astype(float, copy=False)
        for k, b, data in self.groups:
            x = q @ k.T
            x *= 1 / math.sqrt(q.shape[1])
            x += b
            high = x.max(axis=1)
            x -= high[:, None]
            np.exp(x, out=x)
            denom = x.sum(axis=1)
            x /= denom[:, None]
            score = high + np.log(denom)
            for value, subset in data.values():
                out = x @ value
                y[subset] = out
                z[subset] = score
        return Observed(y, z)


def energy(y):
    return np.sum(y * y, axis=(0, -1))


def contrast(y):
    """Pairwise, with books in the leading dimension."""
    centered = y - y.mean(axis=0, keepdims=True)
    return len(y) * energy(centered)


def effects(goal, estimate):
    """goal is [book,token,coord], estimate [book,method,token,coord]."""
    diff = estimate.y - goal.y[:, None]
    count = diff.shape[1]
    normal = estimate.z - goal.z[:, None]
    squared = (normal * normal).sum(axis=0)
    return np.stack(
        (
            np.broadcast_to(energy(goal.y), (count, len(goal.y[0]))),
            energy(diff),
            np.broadcast_to(contrast(goal.y), (count, len(goal.y[0]))),
            contrast(diff),
            squared,
            np.full_like(squared, len(goal.y)),
        ),
        axis=-1,
    )


def metrics(sums):
    power, error, separation, change, bias, n = np.moveaxis(sums, -1, 0)
    if np.any(n <= 0) or np.any(sums < 0):
        raise ValueError("Invalid accumulated scores")
    return dict(
        relative=np.sqrt(error / np.maximum(power, 1.0e-30)),
        paired=np.sqrt(change / np.maximum(separation, 1.0e-30)),
        rmse_z=np.sqrt(bias / n),
        response_energy=power,
        square_error=error,
        change_energy=separation,
        change_error=change,
        z_pairs=n,
    )


def resample(owner, reps=20000, seed=7841):
    if owner.ndim != 1 or not len(owner) or reps < 1:
        raise ValueError("Expect distinct request identifiers")
    rng = np.random.default_rng(seed)
    values = np.zeros((reps, len(owner)), dtype="i")
    for item in np.unique(owner):
        idx = np.flatnonzero(owner == item)
        n = len(idx)
        sample = rng.integers(n, size=(reps, n)) + n * np.arange(reps)[:, None]
        values[:, idx] = np.bincount(sample.ravel(), minlength=n * reps).reshape(reps, n)
    return values


def compare(field, direct, samples):
    if (
        field.ndim != 2
        or field.shape != direct.shape
        or field.shape[1] != 6
        or not np.array_equal(field[:, [0, 2, 5]], direct[:, [0, 2, 5]])
        or samples.shape[1] != len(field)
    ):
        raise ValueError("Unpaired scores")
    true = [metrics(x.sum(axis=0)) for x in (field, direct)]
    boot = [metrics(samples @ x) for x in (field, direct)]
    rows = []
    for key in ("relative", "paired"):
        f, r = [a[key] for a in true]
        lo, hi, low, high = np.quantile(
            boot[0][key] - boot[1][key], [0.025, 0.975, 0.00625, 0.99375]
        )
        rows.append(
            dict(
                metric=key,
                field=f,
                direct=r,
                delta=f - r,
                lo=lo,
                hi=hi,
                lower=low,
                upper=high,
                n=len(field),
                draws=len(samples),
            )
        )
    return rows


def decision(score, owner, teacher=None):
    if score.ndim != 2 or score.shape[0] != len(owner) or not np.isfinite(score).all():
        raise ValueError("Unaligned scores")
    order = np.argsort(-score, axis=1, kind="stable")
    choice = order[:, 0]
    hit = choice == owner
    result = dict(
        n=len(owner),
        correct=int(hit.sum()),
        rate=hit.mean(),
        agreement=int(np.sum(choice == teacher)) if teacher is not None else "",
        top2=int(np.any(order[:, :2] == owner[:, None], axis=1).sum()),
        ties=int(np.sum((score == np.max(score, axis=1, keepdims=True)).sum(axis=1) > 1)),
    )
    for i in range(score.shape[1]):
        result[f"hits_{i}"] = int(np.sum((owner == i) & hit))
        result[f"requests_{i}"] = int(np.sum(owner == i))
    return result
