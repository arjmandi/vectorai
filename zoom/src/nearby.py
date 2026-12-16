"""Question tokens as reset points of two fields at each proposed quotation."""

from dataclasses import dataclass

import numpy as np

from .beacon import locate, require
from .beacon_field import predictors
from .native import extension

VIEWS = ("small", "large", "bag", "window", "field")
KINDS = ("bag", "window", "field")
SCALES = (4, 16, 64)
BASE = 16
WIDTH = BASE + 6 * len(SCALES)


@dataclass
class Streams:
    question: np.ndarray
    qp: np.ndarray
    document: np.ndarray
    dp: np.ndarray
    addresses: np.ndarray

    @classmethod
    def from_sources(cls, q, d, ids):
        return cls(q.token, q.ptr, d.token, d.ptr, ids)

    def verify(self, y, spans=None):
        for v, p in ((self.question, self.qp), (self.document, self.dp)):
            require(
                v.ndim == p.ndim == 1
                and p.size > 1
                and p[0] == 0
                and p[-1] == len(v)
                and p.dtype.kind == "i"
                and v.dtype.kind in "iu"
                and np.all(p[1:] > p[:-1])
                and np.diff(p).max() <= 384
                and v.min() >= 0
                and v.max() < 65536,
                "Bad token stream",
            )
        ids = self.addresses
        require(
            ids.shape == y["lengths"].shape
            and ids.dtype.kind in "iu"
            and ids.min() >= 0
            and ids.max() < len(self.dp) - 1
            and np.all(np.diff(np.sort(ids.astype(int), axis=1), axis=1) > 0)
            and np.array_equal(np.diff(self.qp), y["question"])
            and np.array_equal(self.question[self.qp[:-1]], y["lead"])
            and np.array_equal(np.diff(self.dp)[ids], y["lengths"]),
            "Changed question or address",
        )
        first = self.dp[ids] + y["head"][:, :, 0].astype(int)
        last = self.dp[ids] + y["head"][:, :, 1].astype(int) - 1
        require(
            np.array_equal(self.document[first], y["initial"])
            and np.array_equal(self.document[last], y["last"]),
            "Changed quotation words",
        )
        if spans is not None:
            require(
                spans.shape == (len(self.document), 2)
                and np.array_equal(spans[first, 0], y["starts"])
                and np.array_equal(spans[last, 1], y["ends"]),
                "Changed quotation offsets",
            )
        return self

    def features(self, y, view):
        require(view in KINDS, "Unknown word observation")
        out = extension("nearby").features(
            self.question,
            self.qp,
            self.document,
            self.dp,
            self.addresses,
            y["head"][:, :, :2].astype("i"),
            KINDS.index(view),
        )
        require(
            out.shape == (*self.addresses.shape, BASE if view == "bag" else WIDTH)
            and np.isfinite(out).all()
            and (out >= 0).all(),
            "Invalid word features",
        )
        return out.astype("f")


def selected(x, rows):
    return {k: v[rows] for k, v in x.items()}


def design(y, extra):
    """The same number of columns and comparisons in the window and exponential designs."""
    local, shared = predictors(y)
    if extra is None:
        return local, shared
    n = len(shared)
    require(
        extra.shape[:2] == (n, 8)
        and extra.ndim == 3
        and extra.shape[2] in (BASE, WIDTH)
        and np.isfinite(extra).all(),
        "Feature shape",
    )
    lead = extra[np.arange(n), locate(y)]
    best = extra.max(axis=1)
    x = np.concatenate((extra, extra - lead[:, None], extra - best[:, None]), axis=2)
    return (
        np.column_stack((local, x.reshape(n * 8, -1))).astype("f", copy=False),
        np.column_stack((shared, lead, best, extra.mean(axis=1))).astype("f", copy=False),
    )


def recurrence(q, d, span, frequency, kind):
    """A deliberately separate solver, visiting every position for every query term."""
    require(kind in KINDS, "Unknown rule")
    a, b = span
    keys = list(dict.fromkeys(int(k) for k in q if k > 1037))
    pos = {k: i for i, k in enumerate(keys)}
    weight = {k: np.log(10.0 / (1 + frequency[k])) for k in keys}
    total = sum(weight.values())
    chains, run, maximum, previous = 0, 0, 0, -2
    for v in d:
        if v not in pos:
            run, previous = 0, -2
        else:
            run = run + 1 if pos[v] == previous + 1 else 1
            previous = pos[v]
            maximum = max(maximum, run)
            chains += int(run >= 2)
    r = np.zeros(BASE if kind == "bag" else WIDTH)
    r[:7] = [
        len(keys),
        total,
        sum(k >= 2400 for k in keys),
        sum(int(k > 1037) for k in d),
        sum(int(k in pos) for k in d[a:b]) / (b - a),
        chains,
        maximum,
    ]
    for k in keys:
        match = d == k
        hits = int(match.sum())
        if not hits:
            continue
        mass = weight[k] / total
        inside = int(match[a:b].any())
        r[7:14] += [1, mass, hits, mass * hits, inside, inside * mass, int(k >= 2400)]
        r[14] = max(r[14], weight[k])
        r[15] = max(r[15], hits)
        if kind == "bag":
            continue
        for z, scale in enumerate(SCALES):
            sides = []
            for side in (match[:a], match[b:][::-1]):
                if kind == "window":
                    value = float(side[-scale:].any())
                else:
                    value = 0.0
                    factor = np.exp(-1.0 / scale)
                    for is_seed in side:
                        if is_seed:
                            value = 1.0
                        value *= factor
                sides.append(value)
            start = BASE + 6 * z
            high = max(sides)
            r[start : start + 6] += [
                mass * sides[0],
                mass * sides[1],
                mass * high,
                mass * min(sides),
                high,
                mass * high * (1 - inside),
            ]
    return r
