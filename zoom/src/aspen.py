"""Active query positions, reusable passage keys, and costs in original coordinates."""

from dataclasses import dataclass

import numpy as np

from .pine import Layout, predict
from .rowan import check

WIDTH = 384
LAYERS = 12
FF = 1536
READERS = ("original", "adapted")
SAMPLES = ("pilot", "tune", "check")
SELECTION = (("heat", 0.125), ("heat", 0.25), ("heat", 0.50), ("matched", 0.25), ("uniform", 0.25))
PRIMARY = ("heat", 0.25, "book12")


@dataclass(frozen=True)
class Plan:
    name: str
    source: str
    start: int
    stop: int
    weight: float = 1.0

    def __post_init__(self):
        check(
            self.source in ("full", "masked", "omit", "book", "aligned", "oracle")
            and 0 <= self.start <= self.stop <= LAYERS
            and 0 < self.weight <= 1
        )
        check((self.source in ("book", "aligned", "oracle")) == (self.start < self.stop))


FULL = Plan("full", "full", 0, 0)
CONFIG = (
    Plan("masked", "masked", 0, 0),
    Plan("omit", "omit", 0, 0),
    *(Plan("book" + str(k), "book", 0, k) for k in (3, 6, 9, 12)),
    Plan("late", "book", 6, 12),
    Plan("half", "book", 0, 12, 0.5),
    Plan("quarter", "book", 0, 12, 0.25),
    Plan("aligned", "aligned", 0, 12),
    Plan("oracle6", "oracle", 0, 6),
    Plan("oracle_late", "oracle", 6, 12),
    Plan("oracle", "oracle", 0, 12),
)
MODES = {e.name: e for e in (FULL, *CONFIG)}
MENU = (("full", 1.0, "full"), *((s, r, p.name) for s, r in SELECTION for p in CONFIG))


def background(segments, first=None):
    """Fixed writer without a question. Optional length shift is a separate diagnostic."""
    n = len(segments)
    lengths = np.array(list(map(len, segments)), int)
    check(n > 0 and lengths.min() >= 1 and lengths.max() <= 384)
    jump = np.full(n, 16, "i") if first is None else np.asarray(first, dtype="i")
    check(jump.shape == (n,) and jump.min() >= 2 and (lengths + jump).max() < 512)
    width = 8 * ((int(lengths.max()) + 10) // 8)
    x = np.zeros((n, width), "i")
    x[:, :2] = [101, 102]
    d = np.zeros_like(x)
    for i, words in enumerate(segments):
        end = len(words) + 2
        x[i, 2:end] = words
        x[i, end] = 102
        d[i, 2 : end + 1] = 1
    at = np.arange(width, dtype="i")[None, :]
    pos = np.where(at == 0, 0, jump[:, None] + at - 2)
    visible = x != 0
    check(np.array_equal(visible.sum(1), lengths + 3))
    return x, d, np.where(visible, pos, 0), visible


def document_index(pack, segments):
    check(len(segments) == len(pack.ids))
    index = np.where(pack.doc, np.arange(pack.ids.shape[1])[None, :] - pack.begin[:, None] + 2, 0)
    for i, row in enumerate(segments):
        check(
            len(row) >= pack.length[i]
            and np.array_equal(pack.ids[i, pack.doc[i]], row[: pack.length[i]])
        )
    return index.astype("i")


@dataclass(frozen=True)
class Route:
    index: np.ndarray
    fresh: np.ndarray
    valid: np.ndarray

    @classmethod
    def make(cls, pack, index, selected):
        n, w = index.shape
        full = pack.ids.shape[1]
        check(
            index.shape == selected.shape
            and selected.dtype == bool
            and index.dtype.kind in "iu"
            and n == len(pack.ids)
            and index.min() >= 0
            and index.max() < full
        )
        i, j = np.nonzero(selected)
        address = index[i, j]
        flag = np.zeros_like(pack.valid)
        flag[i, address] = True
        check(
            flag.sum() == len(i)
            and np.all(pack.valid[i, address])
            and not ((pack.valid & ~pack.doc) & ~flag).any()
        )
        out = np.broadcast_to(w + np.arange(full), (n, full)).astype("i").copy()
        out[i, address] = j
        return cls(out, flag, pack.valid)

    def mask(self, weight):
        check(0 < weight <= 1)
        if weight == 1:
            return self.valid[:, None, None, :]
        v = np.where(self.fresh, 0.0, np.log(weight))
        return np.where(self.valid, v, -np.inf).astype("f")[:, None, None, :]


@dataclass(frozen=True)
class Layouts:
    layout: Layout
    early: Route
    late: Route

    @classmethod
    def make(cls, pack, prediction, selector, rate):
        cost = predict(prediction, pack.length, selector, rate)
        p = Layout.make(pack, cost)
        early = Route.make(pack, p.early, p.first)
        late = Route.make(pack, p.late, p.final)
        check(not (late.fresh & ~early.fresh).any())
        return cls(p, early, late)


def multiply(rows, attention, last):
    return rows * (4 * WIDTH * WIDTH + 2 * WIDTH * FF) + 2 * WIDTH * (attention + last)


def bill(pack, path, plan):
    n, w = pack.ids.shape
    full = pack.bill.astype(np.int64)
    whole = plan.source in ("full", "masked")
    if whole:
        x = y = full
        a = b = w
    else:
        x = path.layout.first.sum(1, dtype=np.int64)
        y = path.layout.final.sum(1, dtype=np.int64)
        a, b = path.layout.first.shape[1], path.layout.final.shape[1]
    charges = {}
    for prefix, h, k, m in (
        ("", x, y, full),
        ("padded_", np.full(n, a, np.int64), np.full(n, b, np.int64), np.full(n, w, np.int64)),
    ):
        rows = 6 * (h + k)
        u = max(0, min(plan.stop, 6) - plan.start)
        v = max(0, plan.stop - max(plan.start, 6))
        pairs = 6 * (h * h + k * k) + u * h * (m - h) + v * k * (m - k)
        charges.update(
            {
                prefix + "layers": rows,
                prefix + "pairs": pairs,
                prefix + "keys": u * (m - h) + v * (m - k),
                prefix + "mac": multiply(rows, pairs, k),
            }
        )
        check((pairs <= 12 * m * m).all() and (rows <= 12 * m).all())
    charges["cache_layers"] = np.full(n, plan.stop - plan.start, np.int64)
    return charges
