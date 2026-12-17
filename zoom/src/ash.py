"""Conditional endpoint restoration from paid logits on an irregular subset."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import logsumexp

from .rowan import TEMP, check

RATES = (0.0, 1 / 64, 0.25, 1.0)
BASIC = ("paid", "forecast", "mass", "mean", "nearest")
HEAT = tuple(f"heat{j}_{mode}" for j in range(len(RATES)) for mode in ("raw", "mass"))
MODES = (*BASIC, *HEAT)


@lru_cache(maxsize=24)
def curves(n, rate):
    check(1 <= n <= 384 and rate in RATES)
    theta = np.arccosh(1 + 0.5 * rate)
    x = np.arange(n + 1, dtype=float)
    return (np.sinh(x * theta) if rate else x, np.cosh((x + 0.5) * theta))


@dataclass(frozen=True)
class Field:
    mask: np.ndarray
    paid: np.ndarray
    raw: np.ndarray
    mass: np.ndarray
    correction: np.ndarray
    shift: np.ndarray
    left: np.ndarray
    right: np.ndarray

    @classmethod
    def make(cls, pred, logit, valid, paid):
        check(
            valid.ndim == 2
            and valid.dtype == paid.dtype == bool
            and valid.shape == paid.shape
            and valid.shape[0] > 0
            and 1 <= valid.shape[1] <= 384
            and not (paid & ~valid).any()
            and paid.any(1).all()
            and not (valid[:, 1:] & ~valid[:, :-1]).any()
            and pred.shape == logit.shape == (*valid.shape, 2)
        )
        check(
            np.isfinite(pred[valid]).all()
            and np.isfinite(logit[paid]).all()
            and (pred[valid] >= 0).all()
            and (np.abs(logit[paid]) < 1000).all()
        )
        p = np.where(valid[:, :, None], np.maximum(1.0e-20, np.asarray(pred, float)), 0.0)
        p /= p.sum(1, keepdims=True)
        a = np.where(paid[:, :, None], np.asarray(logit, float), 0.0)
        b = TEMP * np.log(np.maximum(1.0e-300, p))
        w = paid[:, :, None]
        shift = TEMP * (
            logsumexp(np.where(w, a / TEMP, -np.inf), axis=1, keepdims=True)
            - np.log((w * p).sum(1, keepdims=True))
        )
        correction = np.where(w, a - b - shift, 0.0)
        n = valid.shape[1]
        z = np.arange(n)
        left = np.maximum.accumulate(np.where(paid, z, -1), axis=1)
        right = np.minimum.accumulate(np.where(paid, z, n)[:, ::-1], axis=1)[:, ::-1]
        return cls(valid, paid, a, b, correction, shift, left, right)

    def extend(self, rate):
        n = self.mask.shape[1]
        row = np.arange(len(self.mask))[:, None]
        x = np.arange(n)
        width = self.mask.sum(1, keepdims=True)
        a, b = self.left, self.right
        prev = self.correction[row, np.maximum(a, 0)]
        nxt = self.correction[row, np.minimum(n - 1, b)]
        both = (a >= 0) & (b < n) & (a < b)
        if rate is None:
            v = np.where(((b == n) | ((a >= 0) & (x - a <= b - x)))[:, :, None], prev, nxt)
        else:
            sine, cosine = curves(n, rate)
            span = np.where(both, b - a, 1)
            lo = np.where(both, sine[np.where(both, b - x, 0)] / sine[span], 0.0)
            hi = np.where(both, sine[np.where(both, x - a, 0)] / sine[span], 0.0)
            hi = np.where(a < 0, cosine[x] / cosine[np.minimum(b, n)], hi)
            lo = np.where(
                b == n,
                cosine[np.maximum(width - 1 - x, 0)] / cosine[np.clip(width - 1 - a, 0, n)],
                lo,
            )
            v = prev * lo[:, :, None] + nxt * hi[:, :, None]
        return np.where(
            self.mask[:, :, None], np.where(self.paid[:, :, None], self.correction, v), 0.0
        )

    def render(self, mode):
        check(mode in MODES)
        active = self.paid[:, :, None]
        missing = self.mask[:, :, None] & ~active
        base = self.mass + self.shift
        if mode == "forecast":
            # Use only the forecast for the relative word scores, preserving the paid gauge.
            y = base
        elif mode == "paid":
            y = np.where(active, self.raw, -5000.0)
        elif mode == "mean":
            move = self.correction.sum(1, keepdims=True) / active.sum(1, keepdims=True)
            y = np.where(active, self.raw, base + move)
        elif mode == "mass":
            y = np.where(active, self.raw, base)
        else:
            if mode == "nearest":
                delta = self.extend(None)
            else:
                index, offset = mode.split("_")
                delta = self.extend(RATES[int(index[4:])])
                if offset == "mass":
                    # For a full row, zero in the dummy slot avoids subtracting two infinities.
                    dummy = ~missing.any(1, keepdims=True)

                    def total(z):
                        return logsumexp(
                            np.where(missing, z / TEMP, np.where(dummy, 0.0, -np.inf)),
                            axis=1,
                            keepdims=True,
                        )

                    delta = delta - TEMP * (total(self.mass + delta) - total(self.mass))
            y = np.where(active, self.raw, base + delta)
        out = np.where(self.mask[:, :, None], y, 0.0)
        check(np.isfinite(out).all())
        return out
