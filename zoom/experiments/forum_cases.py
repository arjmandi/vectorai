"""Isolate truth files, priced responses and address permutations in the forum benchmark."""

import csv
from dataclasses import dataclass

import numpy as np

from src.discount_curve import discounts
from src.forum_zoom import WIDTHS, Seen, improvements, menu
from src.forum_zoom import path as reorder
from src.nano_order import measure
from src.review_discount import ranks

from .forum_fetch import HOME
from .forum_index import DEV, load, path
from .nano_purchase import fixed, metrics
from .nano_rank import STATIC

VIEWS = ("title", "full")


def reviews(task, proposal, view):
    return path(task, view, "cross-" + proposal)


def labels(b):
    ans = [set() for _ in b.qid]
    with (HOME / b.task / "qrels/test.tsv").open() as f:
        for record in csv.DictReader(f, delimiter="\t"):
            j = b.qid[record["query-id"]]
            k = b.did[record["corpus-id"]]
            if float(record["score"]) > 0:
                ans[j].add(k)
    if not all(ans):
        raise ValueError(f"{b.task} includes {sum(not r for r in ans)} ungraded queries")
    return ans


def blocks(n):
    for i in range(0, n, 50):
        yield slice(i, min(n, i + 50))


def viewchoice(depth, idx):
    return f"{depth}_{idx}"


@dataclass
class Input:
    name: str
    proposal: str
    ids: np.ndarray
    positions: np.ndarray
    title: np.ndarray
    full: np.ndarray
    tcost: np.ndarray
    bcost: np.ndarray

    @classmethod
    def read(cls, name, proposal="full"):
        with np.load(path(name, proposal)) as f:
            ids = f["static"][:, :32]
            positions = ranks(ids, [f[k] for k in STATIC])
        a = []
        costs = []
        for view in VIEWS:
            with np.load(reviews(name, proposal, view)) as f:
                np.testing.assert_array_equal(ids, f["ids"])
                a.append(f["logits"].astype("d"))
                costs.append(f["lengths"].astype("i"))
        return cls(name, proposal, ids, positions, *a, *costs)

    def opened(self, d, sl=slice(None)):
        return Seen.first(
            self.ids[sl], self.title[sl, :d], self.tcost[sl], self.bcost[sl], self.positions[sl]
        )

    def fees(self, ratio):
        return [int(np.floor(self.bcost[sl, :16].sum() * ratio)) for sl in blocks(len(self.ids))]


@dataclass
class Grade:
    y: np.ndarray
    count: np.ndarray
    recall: np.ndarray
    late: np.ndarray
    marked: np.ndarray

    @classmethod
    def read(cls, x, *, release_test=False):
        if x.name not in DEV and not release_test:
            raise ValueError("Held community")
        b = load(x.name)
        truth = labels(b)
        count = np.array([len(row) for row in truth])
        with np.load(path(x.name, x.proposal)) as f:
            full = f["static"][:, :100]
        np.testing.assert_array_equal(x.ids, full[:, :32])
        h = np.array([[i in ref for i in line] for line, ref in zip(full, truth, strict=True)])
        y = h[:, :32]
        norm = discounts(10).cumsum()[np.minimum(count, 10) - 1]
        g = cls(y, count, h.sum(1) / count, h.any(1) & ~y[:, :4].any(1), y / norm[:, None])
        v = g.evaluate(fixed(x.ids, x.full)[:, 0:1])[:, 0]
        np.testing.assert_allclose(v, measure(full, truth), rtol=0.0, atol=2e-15)
        return g

    def evaluate(self, order):
        return metrics(self.y, order, self.count, self.recall)


@dataclass
class Cases:
    seen: Seen
    delta: np.ndarray
    weight: np.ndarray
    gain: np.ndarray

    @classmethod
    def fit(cls, b, g, d):
        if b.name not in DEV:
            raise ValueError("No training on new communities")
        x = b.opened(d)
        delta = np.take_along_axis(b.full, x.order, 1) - x.title
        weight = np.take_along_axis(g.marked, x.order, 1)
        return cls(x, delta, weight, improvements(x.title, delta, x.ids, weight))


def join(cases):
    def stack(items):
        return np.vstack(items)

    obj = Seen(*[stack([getattr(x.seen, k) for x in cases]) for k in Seen.__dataclass_fields__])
    return Cases(obj, *[stack([getattr(x, k) for x in cases]) for k in ("delta", "weight", "gain")])


def plans(x, g, d, sl=slice(None)):
    """Grading table. Every row may use different actual completion scores."""
    s = x.opened(d, sl)
    base = s.order
    delta = np.take_along_axis(x.full[sl], base, 1) - s.title
    states = menu(d)
    m = np.stack([reorder(s.title, delta, ac, s.ids) for ac in states], axis=1)
    n = len(m)
    perm = np.broadcast_to(np.arange(32), (n, len(states), 32)).copy()
    perm[:, :, :d] = np.take_along_axis(base[:, None, :], m, 2)
    grade = metrics(g.y[sl], perm, g.count[sl], g.recall[sl])
    costs = s.price()
    k = np.array([ac.count for ac in states])
    prices = costs[:, np.searchsorted(np.unique(k), k)]
    return perm, grade, prices


def controls(x, g):
    """Fixed title depths, full depths, both at equal weights and every fixed cascade."""
    keys = []
    data = []
    fees = []
    calls = []
    n = len(x.ids)
    for name, z, c, m in (
        ("title", x.title, x.tcost, 1),
        ("full", x.full, x.bcost, 1),
        ("both", x.full + x.title, x.tcost + x.bcost, 2),
    ):
        keys.extend([name + "_" + str(w) for w in range(33)])
        data.append(g.evaluate(fixed(x.ids, z)))
        fees.append(np.column_stack([np.zeros(n, "i"), c.cumsum(1)]))
        calls.extend(np.arange(33) * m)
    for d in WIDTHS:
        _, val, fee = plans(x, g, d)
        keys.extend(["cascade_" + viewchoice(d, ac.name) for ac in menu(d)])
        calls.extend([d + ac.count for ac in menu(d)])
        data.append(val)
        fees.append(fee)
    values = np.concatenate(data, axis=1)
    cost = np.concatenate(fees, axis=1)
    assert cost.shape == values.shape[:2] == (n, len(keys))
    return keys, values, cost, np.array(calls)
