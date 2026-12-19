"""Coverage-optimal crops for a posterior on legal answer intervals."""

from dataclasses import dataclass

import numpy as np


def positive(x):
    y = np.asarray(x, dtype="d")
    if not np.isfinite(y).all() or y.ndim not in (1, 2) or not y.size:
        raise ValueError("Expected finite nonempty weights")
    exp = np.exp(y - y.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def endpoints(raw, cap=30, temp=1.0):
    """An interval law conditioned jointly on correct orientation and legal length.

    Compute both endpoint marginals using two positive sliding sums.
    """
    raw = np.asarray(raw, "d")
    if (
        raw.ndim != 2
        or len(raw) == 0
        or raw.shape[1] < 2
        or cap < 1
        or temp <= 0
        or not np.isfinite(temp)
    ):
        raise ValueError("Invalid logits, maximum length or temperature")
    a, b = positive(raw[:, :2].T / temp)
    size = min(cap, len(a))
    box = np.ones(size)
    start = a * np.convolve(b, box, mode="full")[size - 1 :]
    end = b * np.convolve(a, box, mode="full")[: len(a)]
    if not start.sum() > 1.0e-200:
        # Extremely separated peaks can underflow their product. Work in a shifted log
        # domain on *valid* pairs instead of returning a spurious all-zero answer.
        left = np.repeat(np.arange(len(a)), size)
        right = left + np.tile(np.arange(size), len(a))
        ok = right < len(a)
        i, j = left[ok], right[ok]
        mass = positive((raw[i, 0] + raw[j, 1]) / temp)
        start = np.bincount(i, mass, minlength=len(a))
        end = np.bincount(j, mass, minlength=len(a))
    return start / start.sum(), end / end.sum()


def prefix(z):
    return np.r_[0.0, np.cumsum(z, dtype="d")]


@dataclass(frozen=True)
class Placement:
    start: int
    end: int
    covered: float


class Windows:
    def __init__(self, start, end=None, minimum=1):
        a, b = [np.asarray(z, "d") for z in (start, start if end is None else end)]
        if (
            a.ndim != 1
            or not len(a)
            or a.shape != b.shape
            or minimum < 1
            or min(a.min(), b.min()) < 0
            or not np.isfinite(a + b).all()
            or not np.isclose(a.sum(), 1.0)
            or not np.isclose(b.sum(), 1.0)
        ):
            raise ValueError("Expected probability marginals")
        self.n = len(a)
        self.minimum = min(minimum, len(a))
        self.A = prefix(a / a.sum())
        self.B = prefix(b / b.sum())
        if (
            np.max(self.B - self.A) > 1.0e-9
            or np.max(self.A[: self.n - self.minimum + 2] - self.B[self.minimum - 1 :]) > 1.0e-9
        ):
            raise ValueError("Incompatible endpoint order or span length")

    @classmethod
    def posterior(cls, raw, cap=30, temp=1.0):
        return cls(*endpoints(raw, cap, temp), minimum=cap)

    def values(self, width):
        if not isinstance(width, (int, np.integer)) or width < self.minimum:
            raise ValueError("The window must be at least as wide as the longest allowed span")
        w = min(width, self.n)
        return (self.B[w:] - self.A[: self.n - w + 1]).clip(0, 1)

    def best(self, width, buffer=0, weight=0.0):
        """One legal crop. Optionally favor covered answers away from its edges."""
        if buffer < 0 or weight < 0 or not np.isfinite(weight):
            raise ValueError("Invalid margin")
        w = min(self.n, width)
        v = self.values(w)
        score = v
        if buffer and weight and w >= self.minimum + 2 * buffer:
            inner = self.values(w - 2 * buffer)
            score = v + weight * inner[buffer:-buffer]
        j = int(np.argmax(score))
        return Placement(j, j + w, float(v[j]))

    def shortest(self, target):
        """Minimum width to meet target under the predicted probability law."""
        if not 0 <= target <= 1.0:
            raise ValueError("Invalid target coverage")
        lo, hi = self.minimum, self.n
        while lo < hi:
            mid = (lo + hi) // 2
            if self.values(mid).max() + 1.0e-14 >= target:
                hi = mid
            else:
                lo = mid + 1
        return self.best(lo)
