"""Independent token matches and the geometry of distinct question words."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, softmax

from .beacon import locate, require
from .data import OUT
from .native import extension
from .nearby import design

DIM = 64
VIEWS = ("single", "peaks", "box", "field")
LEVELS = (4, 16, 64)
BASE = 12
JOINT = 7 * len(LEVELS)
SIZE = BASE + 3 * JOINT
WEIGHT = OUT / "gather.safetensors"


def normalized(z):
    x = np.asarray(z, dtype="f")
    r = np.linalg.norm(x, axis=-1, keepdims=True)
    require(np.isfinite(r).all() and (r > 1e-8).all(), "Bad token length")
    return x / r


def pack(x):
    require(
        x.ndim == 2
        and x.shape[1] == DIM
        and np.isfinite(x).all()
        and np.all(abs(np.linalg.norm(x, axis=1) - 1.0) < 2e-5),
        "Expected normalized tokens",
    )
    return np.rint(127 * x).clip(-127, 127).astype(np.int8)


class Map:
    def __init__(self, path=WEIGHT):
        from safetensors.numpy import load_file

        self.w = load_file(str(path))
        fields = {
            (k + "." + w): ((d, 384) if w == "weight" else (d,))
            for k, d in (("question", 64), ("document", 64), ("gate", 1))
            for w in ("weight", "bias")
        }
        require(
            set(self.w) == set(fields)
            and all(
                t.shape == fields[k] and t.dtype == np.float32 and np.isfinite(t).all()
                for k, t in self.w.items()
            ),
            "Different projection",
        )

    def linear(self, x, name):
        return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]

    def forward(self, x, query=False, chunk=4096):
        require(
            x.ndim == 2 and x.shape[1] == 384 and len(x) > 0 and chunk > 0, "Check frozen states"
        )
        tokens = np.empty((len(x), 64), "f")
        gates = np.empty(len(x), "f")
        for start in range(0, len(x), chunk):
            block = slice(start, start + chunk)
            z = x[block].astype("f")
            z -= z.mean(1, keepdims=True)
            z /= np.sqrt(np.mean(z * z, axis=1, keepdims=True) + 1e-5)
            tokens[block] = normalized(self.linear(z, "question" if query else "document"))
            if query:
                gates[block] = 2 * expit(self.linear(z, "gate").ravel())
        return (tokens, gates) if query else tokens


def trace(z, scale, box=False):
    a = np.asarray(z, float)
    require(type(scale) is int and type(box) is bool, "Scale and kernel")
    return extension("gather").gradient(a, scale, box)


def matrix(n, s, box):
    t = np.arange(n)
    d = np.abs(t[:, None] - t)
    return (d <= s).astype(float) if box else np.exp(-d / s)


def direct(score, weight, a, b):
    """Dense matrix evaluation in float64. No calls to the fast response solver."""
    score = np.asarray(score, float)
    weight = np.asarray(weight, float)
    h, n = score.shape
    w = weight / weight.sum()
    top = score.max(1)
    prob = softmax(24 * score, axis=1)
    delta = top - w @ top
    out = [
        7 * weight @ top,
        top.mean(),
        w @ top,
        top.min(),
        top.max(),
        np.sqrt(w @ (delta**2)),
        w @ prob.max(1),
        w @ np.sum(prob * score, 1),
        -w @ np.sum(prob * np.log(prob), 1),
        w @ w,
        weight.mean(),
        weight.max(),
    ]
    for view in VIEWS[1:]:
        p = prob
        if view == "peaks":
            p = np.zeros_like(score)
            p[np.arange(h), np.argmax(score, axis=1)] = 1.0
        total = w @ p
        for s in LEVELS:
            k = matrix(n, s, view == "box")
            mass = k @ total
            pair = p @ k @ p.T
            np.fill_diagonal(pair, 0.0)
            if h > 1:
                child = pair @ w / (1 - w)
                rate = w * (1 - w)
                rate /= rate.sum()
                value = rate @ child
                state = (
                    value,
                    value - k.mean(),
                    child.min(),
                    child.max(),
                    np.sqrt(rate @ ((child - value) ** 2)),
                )
            else:
                state = (0.0,) * 5
            out.extend((*state, mass.max(), total @ k[:, a:b].max(1)))
    return np.array(out)


def pick(all_stats, view):
    require(
        view in VIEWS and all_stats.ndim == 3 and all_stats.shape[1:] == (8, SIZE),
        "Wrong observations",
    )
    if view == "single":
        return all_stats[:, :, :BASE]
    u = BASE + JOINT * (VIEWS.index(view) - 1)
    return np.concatenate((all_stats[:, :, :BASE], all_stats[:, :, u : u + JOINT]), axis=-1)


def extra(y, visible, features, view):
    raw = pick(features, view)
    n = len(features)
    lead = raw[np.arange(n), locate(y)]
    spread = raw.max(1)
    v = np.concatenate((raw, raw - lead[:, None], raw - spread[:, None]), axis=2)
    s = np.column_stack((lead, spread, raw.mean(1)))
    base, shared = visible
    require(base.shape[0] == 8 * n and shared.shape[0] == n, "Changed lexical features")
    return np.column_stack((base, v.reshape(n * 8, -1))).astype("f", copy=False), np.column_stack(
        (shared, s)
    ).astype("f", copy=False)


def lexical(y, streams):
    return design(y, streams.features(y, "bag"))


@dataclass
class Tokens:
    q: np.ndarray
    g: np.ndarray
    qp: np.ndarray
    d: np.ndarray
    dp: np.ndarray

    def checked(self, y, ids):
        require(
            len(self.q) == len(self.g)
            and self.g.ndim == 1
            and np.all((self.g > 0) & (self.g <= 2))
            and ids.shape == y["lengths"].shape
            and ids.dtype.kind in "iu"
            and ids.min() >= 0
            and ids.max() < len(self.dp) - 1,
            "Invalid tokens or request",
        )
        for v, p in ((self.q, self.qp), (self.d, self.dp)):
            require(
                p.ndim == 1
                and len(p) > 1
                and p.dtype.kind == "i"
                and p[0] == 0
                and p[-1] == len(v)
                and v.shape == (len(v), 64)
                and np.all((np.diff(p) > 0) & (np.diff(p) <= 384))
                and np.isfinite(v).all()
                and np.all(abs(np.linalg.norm(v, axis=1) - 1) < 1e-4),
                "Invalid code",
            )
        require(
            np.array_equal(np.diff(self.qp), y["question"])
            and np.array_equal(np.diff(self.dp)[ids], y["lengths"]),
            "Text lengths changed",
        )
        return self

    def analyze(self, y, ids, view=None, block=96):
        self.checked(y, ids)
        require(view is None or view in VIEWS, "Unknown view")
        require(type(block) is int and block > 0, "Invalid batch")
        mode = -1 if view is None else VIEWS.index(view)
        n = len(ids)
        lengths = np.diff(self.dp)[ids.ravel()]
        qlength = np.repeat(np.diff(self.qp), 8)
        order = np.argsort(lengths + 12 * qlength, kind="stable")
        shape = np.column_stack((qlength, lengths, y["head"][:, :, :2].reshape(-1, 2))).astype("i")
        out = np.empty((8 * n, SIZE), "f")
        solver = extension("gather")
        for offset in range(0, len(order), block):
            b = order[offset : offset + block]
            q, doc = b // 8, ids.ravel()[b]
            qi = self.qp[q, None] + np.minimum(np.arange(qlength[b].max()), qlength[b, None] - 1)
            di = self.dp[doc, None] + np.minimum(np.arange(lengths[b].max()), lengths[b, None] - 1)
            score = self.q[qi] @ self.d[di].transpose(0, 2, 1)
            out[b] = solver.analyze(score, self.g[qi], shape[b], mode)
        require(np.isfinite(out).all(), "Missing locality")
        return out.reshape(n, 8, SIZE)
