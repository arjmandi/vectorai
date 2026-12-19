"""Independent CPU readouts, including diagnostics for zero padding."""

import hashlib
import os
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .gauge import K
from .last_live import best
from .vertex_data import D, N
from .vertex_support import checked_ptr

WHEEL = "8f6860e0f814aa207db202076909409ad2eb73a8de9bf2032ae3335466d2a478"
CORE = "66c08c62222680efd0469270b65c8a9418676af8bc14fbc09d26b168aca419ab"
KERNEL = "5ef7dd22cac1335dfd66ae7336abe71371dc5c2f5ee72104ed07dd2dc39970e2"
ADD = 1.125
LIBRARY = ("variable", "positive", "blocks", "equal")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def release():
    import maxsim_cpu as mx

    if (
        platform.machine() != "arm64"
        or sys.platform != "darwin"
        or sys.version_info[:2] != (3, 12)
        or version("maxsim-cpu") != "0.1.0"
        or digest(mx.__file__) != CORE
        or digest(mx.maxsim_cpu.__file__) != KERNEL
        or os.environ.get("RAYON_NUM_THREADS") != "1"
        or os.environ.get("VECLIB_MAXIMUM_THREADS") != "1"
    ):
        raise RuntimeError("The kernel or the execution environment changed")
    return dict(mx_wheel=WHEEL, mx_core=CORE, mx_kernel=KERNEL, rayon=1, vec=1)


def shift(x):
    if x.ndim != 2 or x.shape[1] != D or x.dtype != np.float32:
        raise ValueError("Check shift inputs")
    z = np.zeros((len(x), D + 16), "f")
    z[:, :D] = x
    z[:, D] = ADD
    return z


def batches(x, p, equal):
    """Equal length runs, or bounded groups with genuine last-word repetition."""
    lengths = np.diff(p)
    rank = np.argsort(lengths, kind="stable")
    h = lengths[rank]
    start = 0
    while start < len(h):
        max_length = h[start] if equal else max(h[start], h[start] * 6 // 5)
        end = int(np.searchsorted(h, max_length, side="right"))
        if not equal:
            end = min(end, start + 128)
        idx = rank[start:end].astype("i")
        source = p[idx, None] + np.minimum(np.arange(h[end - 1]), lengths[idx, None] - 1)
        yield idx, np.ascontiguousarray(x[source])
        start = end


class Library:
    """The actual wheel consumes a list or equal-sized contiguous slices."""

    def __init__(self, x, p, name):
        import maxsim_cpu as mx

        if (
            name not in LIBRARY
            or x.shape != (len(x), D)
            or x.dtype != np.float32
            or not np.isfinite(x).all()
        ):
            raise ValueError("Invalid query or method")
        self.mx = mx
        self.name = name
        ptr = checked_ptr(p, len(x))
        self.groups = len(ptr) - 1
        self.shifted = name == "positive"
        self.positions = 0
        self.size = 0
        if name in ("positive", "variable"):
            u = shift(x) if self.shifted else x
            self.docs = [u[i:j] for i, j in zip(ptr[:-1], ptr[1:], strict=True)]
            self.positions = len(x)
            self.size = u.nbytes
            self.tiles = None
        else:
            self.tiles = list(batches(x, ptr, name == "equal"))
            for idx, a in self.tiles:
                self.positions += len(idx) * a.shape[1]
                self.size += idx.nbytes + a.nbytes

    def full(self, q):
        if self.tiles is None:
            v = shift(q) if self.shifted else q
            scores = self.mx.maxsim_scores_variable(v, self.docs)
        else:
            scores = np.empty(self.groups, "f")
            for idx, a in self.tiles:
                scores[idx] = self.mx.maxsim_scores(q, a)
        y = scores.astype(float) / N
        if self.shifted:
            y -= ADD**2
        return y

    def top(self, q):
        scores = self.full(q)
        idx = best(scores, K)
        return idx, scores[idx]


def adversary():
    """64 passages. Shortest has the most negative maximum before padding."""
    x = np.zeros((64 * 11 - 32, D), "f")
    q = np.zeros((N, D), "f")
    q[:, 0] = 1.0
    p = np.r_[0, np.cumsum(np.resize([10, 11], 64))]
    for i, (lo, hi) in enumerate(zip(p[:-1], p[1:], strict=True)):
        x[lo:hi, 0] = -1.0 if i % 2 == 0 else -0.5
        x[lo:hi, 1] = np.sqrt(1.0 - x[lo:hi, 0] ** 2)
    return x, p, q
