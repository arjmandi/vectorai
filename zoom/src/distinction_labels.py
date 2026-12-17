"""Train only on complete references from other books. One operation per intact unit."""

import numpy as np

from .native import extension
from .portrait import CAPS, ensure
from .story_signals import LEX

REPEATS = 6


def words(s):
    return tuple(LEX.findall(s.lower()))


def encode(groups, reference):
    labels = {}

    def codes(rows):
        return np.fromiter((labels.setdefault(x, len(labels)) for x in rows), "i")

    x = codes(w for g in groups for w in g)
    return x, np.r_[0, np.cumsum(list(map(len, groups)))].astype("i"), codes(reference)


def gains(groups, reference, visible):
    active = np.asarray(visible)
    ensure(
        active.dtype == bool
        and active.ndim == 2
        and active.shape[1] == len(groups)
        and active.size > 0
    )
    return extension("ordered_margins").all(*encode(groups, reference), active)


def rewards(delta, base, visible, width, m):
    """F1 increment with the original denominator, also returned on the scale of match counts."""
    before = base[:, None] - visible * delta
    start = m + (visible @ width)[:, None] - visible * width
    after = start + width
    old = before / np.maximum(start, 1)
    adjusted = delta - old * width
    effect = 2 * adjusted / np.maximum(1, after)
    ensure((before >= 0).all() and (delta >= 0).all() and (delta <= width).all())
    return adjusted, effect


def hazards(rate, size, amount):
    x = np.asarray(rate, float)
    c = np.asarray(size, float)
    target = np.minimum(amount, c.sum())
    ensure(
        x.shape == c.shape
        and x.ndim == 1
        and x.size > 0
        and (x > 0).all()
        and (c > 0).all()
        and np.isfinite(x).all()
        and np.isfinite(c).all()
        and target.ndim == 1
        and (target >= 0).all()
    )
    # A monotone one-dimensional solve selects time by expected whitespace count.
    lo = np.zeros(len(target))
    hi = np.full(len(target), 40 / x.min())
    for _ in range(56):
        t = (lo + hi) / 2
        y = -np.expm1(-t[:, None] * x)
        short = y @ c < target
        lo, hi = np.where(short, t, lo), np.where(short, hi, t)
    ans = -np.expm1(-((lo + hi) / 2)[:, None] * x)
    ans[target == c.sum()] = 1
    ans[target == 0] = 0
    ensure(np.max(abs(ans @ c - target), initial=0) < 1e-7)
    return ans


def masks(rate, cost, rng):
    # Shared random thresholds across scales couple the three independent-site laws.
    z = (rate - rate.mean()) / max(0.001, rate.std())
    v = np.exp(np.clip(1.7 * z, -3, 3))
    amount = (0.5 + (rng.random(REPEATS) + np.arange(REPEATS)) / REPEATS) * np.array(CAPS)[:, None]
    p = hazards(v, cost, amount.ravel()).reshape(len(CAPS), REPEATS, len(cost))
    active = rng.random((1, REPEATS, len(cost))) < p
    ensure((active[:-1] <= active[1:]).all())
    return np.vstack([np.zeros((1, len(cost)), bool), active.reshape(-1, len(cost))])


def targets(units, rate, cost, refs, rng):
    n = len(units)
    ensure(n == len(rate) == len(cost) > 0 and refs)
    groups = list(map(words, units))
    width = np.array(list(map(len, groups)))
    active = masks(rate, cost, rng)
    y = np.zeros((len(active), n, 3))
    for ref in refs:
        t = words(ref)
        g, b = gains(groups, t, active)
        a, f = rewards(g, b, active, width, len(t))
        y += np.stack([g, a, f], axis=2) / len(refs)
    local = y[1:].reshape(len(CAPS), REPEATS, n, 3).mean(1)
    # A simple empty-context score and the three conditional forecasts.
    labels = np.column_stack([y[0, :, 0], local[:, :, 0].T, local[:, :, 1].T]) / (cost[:, None] + 4)
    ensure(labels.shape == (n, 7) and np.isfinite(labels).all())
    stat = dict(
        units=n,
        refs=len(refs),
        words=int(cost.sum()),
        calls=len(active) * n * len(refs),
        empty=float(y[0, :, 0].sum()),
        **{
            f"{k}{i}": float(value)
            for i in range(len(CAPS))
            for k, value in (
                ("visible", np.mean((active[1:] @ cost).reshape(len(CAPS), REPEATS)[i])),
                ("gain", local[i, :, 0].sum()),
                ("adjusted", local[i, :, 1].sum()),
                ("negative", (local[i, :, 2] < 0).sum()),
            )
        },
    )
    return labels, stat
