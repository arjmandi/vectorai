"""Concentration and decay of support as an authentic quotation comes into view."""

from dataclasses import dataclass

import numpy as np

from .petal import check

SHAPES = ("integral", "echo", "onset", "finish")
TAU = 16.0
ZERO = 1e-10


def wave(t, a, b, tag):
    """Observe the entire causal model response to a putative quotation [a,b)."""
    t, left, right = np.broadcast_arrays(np.asarray(t, "d"), np.asarray(a, "d"), np.asarray(b, "d"))
    width = right - left
    check((width > 0).all() and np.isfinite(width).all() and np.isfinite(t).all())
    exposure = np.clip(t - left, 0, width)
    if tag == "integral":
        return exposure / width
    if tag == "echo":
        return (
            (-np.expm1(-exposure / TAU)) * (TAU / width) * np.exp(-np.maximum(t - right, 0.0) / TAU)
        )
    if tag == "onset":
        return (t >= left + 1).astype("d")
    if tag == "finish":
        return (t >= right).astype("d")
    raise ValueError(tag)


def residual(x, axis, trend):
    # x has dimensions series, sample, channel. A series may have just two samples.
    check(x.ndim == 3 and x.shape[1] == len(axis) and len(axis) >= 2 and np.all(np.diff(axis) > 0))
    u = x - x.mean(axis=1, keepdims=True)
    if trend:
        v = axis.astype("d") - axis.mean()
        v /= np.linalg.norm(v)
        q = np.einsum("ntc,t->nc", u, v)
        u -= q[:, None, :] * v[None, :, None]
    return u


@dataclass(frozen=True)
class Fit:
    norm: np.ndarray
    slope: np.ndarray
    change: np.ndarray
    agreement: np.ndarray
    reduction: np.ndarray


def profile(axis, signals, shapes, trend):
    """Profile all pairs of sampled signals and shapes with common sample coordinates."""
    s = np.asarray(signals, "d")
    x = np.asarray(shapes, "d")
    check(s.ndim == x.ndim == 2 and len(s) == x.shape[1] == len(axis))
    check(np.isfinite(s).all() and np.isfinite(x).all())
    v = residual(s[None], axis, trend)[0]
    u = residual(x[:, :, None], axis, trend)[..., 0]
    n = np.linalg.norm(u, axis=1)
    m = np.linalg.norm(v, axis=0)
    n[n <= ZERO] = 0.0
    m[m <= ZERO] = 0.0
    delta = np.zeros((len(u), v.shape[1]))
    np.divide(u @ v, n[:, None], out=delta, where=(n > 0)[:, None])
    delta[:, m == 0] = 0
    coefficient = np.divide(delta, n[:, None], out=np.zeros_like(delta), where=(n > 0)[:, None])
    corr = np.divide(delta, m[None, :], out=np.zeros_like(delta), where=(m > 0)[None, :])
    check(np.max(abs(corr)) < 1 + 1e-8)
    return Fit(n, coefficient, delta, corr, delta * delta)


@dataclass(frozen=True)
class Curve:
    axis: np.ndarray
    logits: np.ndarray
    start: int
    stop: int

    @property
    def size(self):
        return self.stop - self.start

    @property
    def signal(self):
        return self.logits[:, :, 0].astype("d") - self.logits[:, :, 1]

    def verify(self):
        t = self.axis
        check(t[0] == self.start < self.stop == t[-1] and np.all(np.diff(t) > 0))
        check(self.logits.shape == (len(t), 28, 2) and np.isfinite(self.logits).all())
        return self

    def inner(self, t):
        """Interpolation saturates only beyond the measured region."""
        a = np.clip(np.asarray(t, "d"), self.start, self.stop)
        j = self.axis.searchsorted(a, "right").clip(1, len(self.axis) - 1)
        p = (a - self.axis[j - 1]) / (self.axis[j] - self.axis[j - 1])
        return (j - 1, j, p)

    def evaluate(self, t, value):
        lo, hi, p = self.inner(t)
        x = np.asarray(value)
        check(x.ndim == 2 and len(x) == len(self.axis))
        return x[lo] + (x[hi] - x[lo]) * p[..., None]


def curves(items, edges, logits, level):
    """The selector sees no measurements beyond the stated level."""
    check(level in (0, 1, 2))
    check(logits.shape == (len(items), 28, 2) and edges[0] == 0 and edges[-1] == len(items))
    use = items[:, 6] <= level
    out = []
    for first, last in zip(edges, edges[1:], strict=False):
        at = np.flatnonzero(use[first:last]) + first
        start, stop = items[first, 3:5]
        curve = Curve(items[at, 5].copy(), logits[at].copy(), int(start), int(stop)).verify()
        if level:
            check(np.diff(curve.axis).max() <= 16 // level)
        out.append(curve)
    return out


def loss(coarse, fine, kind):
    check(kind in ("last", "mean4"))
    check(coarse.start == fine.start and coarse.stop == fine.stop)
    loc = np.searchsorted(fine.axis, coarse.axis)
    check(
        np.array_equal(fine.axis[loc], coarse.axis)
        and np.array_equal(fine.logits[loc], coarse.logits)
    )
    select = slice(-1, None) if kind == "last" else slice(-4, None)
    low = coarse.signal[:, select].mean(1)
    high = fine.signal[:, select].mean(1)
    measured = np.zeros(len(high), bool)
    measured[loc] = True
    predicted = np.interp(fine.axis, coarse.axis, low)
    check(np.array_equal(predicted[measured], high[measured]))
    errors = np.abs(predicted - high)
    moved = (predicted > 0) != (high > 0)
    true = np.diff(high)
    projected = np.diff(low)
    retained = abs(projected).sum()
    variation = abs(true).sum()
    starts = loc[:-1]
    inc = np.add.reduceat(true.clip(min=0), starts)
    dec = np.add.reduceat((-true).clip(min=0), starts)
    hidden = 2 * np.minimum(inc, dec)
    check(np.allclose(inc - dec, projected, atol=1e-10))
    check(abs(variation - retained - hidden.sum()) < 1e-9)
    check(moved.sum() <= len(high) - len(low))
    return dict(
        words=fine.size,
        probes=len(low),
        dense=len(high),
        missing=int((~measured).sum()),
        error=float(errors.sum()),
        square=float(errors @ errors),
        peak=float(errors.max()),
        lost=int((moved & (high > 0)).sum()),
        extra=int((moved & (predicted > 0)).sum()),
        altered=int(moved.any()),
        variation=float(variation),
        retained=float(retained),
        concealed=float(hidden.sum()),
        reversals=int(np.sum(hidden > 1e-9)),
    )
