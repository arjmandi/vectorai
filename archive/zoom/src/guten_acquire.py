"""Causal calls, strong fixed controls and a separate hindsight inspection bound."""

from dataclasses import dataclass
from time import perf_counter as clock

import numpy as np

from .guten import WIDTHS, check, nested
from .guten_features import PREFIXES
from .guten_inspect import CAPS, Problem, ceilings, divide, full, inspect, mass, minimum
from .guten_rank import CANDIDATES as K

NAMES = tuple("cap" + str(delta) if delta is not None else "unbounded" for delta in CAPS)
ORDERS = ("original", "prior")
STANDARD = ("zero",) + tuple(f"{k}{i}" for k in ORDERS for i in range(1, K + 1))
ACCESS = ("choose", "prefix")
EXACT = tuple(k + "_" + v for v in NAMES for k in ACCESS)
SEEN = tuple(k + str(j) for k in ["read"] for j in PREFIXES)
MENU = EXACT + STANDARD
WIDTH = len(WIDTHS)


def scores(z, tag):
    check(tag in ("initial", "read"))
    return 0.5 * z[tag + "_middle"] + 0.5 * z[tag + "_rank"]


def pack(order):
    result = np.full(K, -1, "i1")
    check(len(order) <= K and len(order) == len(set(order)))
    result[: len(order)] = order
    return result


@dataclass(frozen=True)
class Quote:
    left: np.ndarray
    right: np.ndarray
    prior: np.ndarray
    x: np.ndarray
    weights: np.ndarray
    n: int

    @classmethod
    def from_bank(cls, z, i, n):
        return cls(
            z["left"][i],
            z["right"][i],
            scores(z, "initial")[i],
            z["shape_syntax_extent"][i],
            z["shape_syntax_mass"][i],
            n,
        )

    def problem(self, name):
        return Problem(self.left, self.right, ceilings(self.prior, CAPS[NAMES.index(name)]), self.n)

    def fallback(self):
        return tuple(
            divide(a, p, m) for a, p, m in zip(self.x, self.weights, mass(self.prior), strict=True)
        )

    def orders(self):
        return (np.arange(K), np.argsort(-self.prior, kind="stable"))


class Reader:
    """A fresh instance for each method. Index before doing any paid arithmetic."""

    def __init__(self, z, i):
        self.z = z
        self.i = i
        self.history = []
        self.over = 0

    def request(self, j, cap):
        check(j not in self.history and 0 <= j < K)
        self.history.append(j)
        k = self.i, j
        z = self.z
        t = 0.5 * z["read_middle"][k] + 0.5 * z["read_rank"][k]
        q = int(mass(t))
        self.over += int(q > cap)
        return divide(z["shape_reply_extent"][k], z["shape_reply_mass"][k], min(q, cap))


def calls(p, read, prefix=False):
    a = inspect(p, lambda j: read.request(j, p.cap[j]), PREFIXES if prefix else None)
    check(a.order == tuple(read.history))
    if prefix:
        check(a.order == tuple(range(len(a.order))) and len(a.order) in (0, *PREFIXES))
    return a


def whole(p, read):
    terms = tuple(p.verify(j, read.request(j, p.cap[j])) for j in range(p.count))
    return terms, full(terms, p.n, p.widths)


def fixed(q, p, acquire):
    terms = q.fallback()
    yield "zero", full(terms, q.n), ()
    for name, order in zip(ORDERS, q.orders(), strict=True):
        reader = acquire()
        t = list(terms)
        for k, j in enumerate(map(int, order), 1):
            t[j] = p.verify(j, reader.request(j, p.cap[j]))
            yield name + str(k), full(t, q.n), tuple(reader.history)


def measure(z, i, n, chosen=None):
    """The control path has no callback into the observations used by any other method."""
    q = Quote.from_bank(z, i, n)

    def acquire():
        return Reader(z, i)

    views = []
    rewards = []
    orders = []
    charges = []
    steps = []
    cost = z["reader_work"][i].astype("i8")
    check(cost.shape == (K, 2) and (cost > 0).all())
    methods = EXACT if chosen is None else MENU
    keys = []

    def add(key, pred, order, turns):
        keys.append(key)
        check(nested(pred.x, n))
        views.append(pred.x)
        rewards.append(pred.gain)
        orders.append(pack(order))
        charges.append(cost[list(order)].sum(0))
        steps.append(turns)

    archive = {}
    timing = np.zeros((len(NAMES), 5), "d")
    lifted = []
    for j, k in enumerate(NAMES):
        p = q.problem(k)
        t0 = clock()
        a = calls(p, acquire())
        t1 = clock()
        b = calls(p, acquire(), True)
        t2 = clock()
        every = acquire()
        all_terms, truth = whole(p, every)
        t3 = clock()
        check(truth.same(a.answer) and truth.same(b.answer))
        add("choose_" + k, a.answer, a.order, len(a.batches))
        add("prefix_" + k, b.answer, b.order, len(b.batches))
        lifted.append(every.over)
        if k == chosen:
            record = p, truth, all_terms, a
        timing[j, :3] = t1 - t0, t2 - t1, t3 - t2
    if chosen is not None:
        p, truth, all_terms, a = record
        t0 = clock()
        for key, pred, order in fixed(q, p, acquire):
            if len(order) == K:
                check(pred.same(truth))
            add(key, pred, order, 1)
        t1 = clock()
        proof = minimum(p, all_terms, cost[:, 0], a.order)
        t2 = clock()
        check(proof.cost <= min(a.price(cost)[0], charges[methods.index("prefix_" + chosen)][0]))
        timing[NAMES.index(chosen), 3:] = t1 - t0, t2 - t1
        archive = dict(
            forced=pack(proof.forced),
            minimum=pack(proof.selected),
            bound=np.array([proof.initial, proof.cost, proof.nodes, proof.branches], "i8"),
        )
    check(tuple(keys) == methods and lifted[-1] == 0 and np.all(np.diff(lifted) <= 0))
    return dict(
        starts=np.stack(views),
        gain=np.stack(rewards),
        ordered=np.stack(orders),
        charge=np.stack(charges),
        rounds=np.array(steps, "i2"),
        over=np.array(lifted, "i2"),
        bill=cost,
        **archive,
    ), timing


def audit(z, n, chosen):
    labels = EXACT if chosen is None else MENU
    shape = len(z["starts"]), len(labels)
    x, y, v = z["starts"], z["gain"], z["ordered"]
    check(x.shape == y.shape == (*shape, WIDTH) and nested(x, n).all() and (y >= 0).all())
    check(
        v.shape == (*shape, K) and z["charge"].shape == (*shape, 2) and z["rounds"].shape == shape
    )
    check(z["over"].shape == (shape[0], len(NAMES)) and (np.diff(z["over"], axis=1) <= 0).all())
    check(
        (z["over"][:, -1] == 0).all()
        and z["bill"].shape == (shape[0], K, 2)
        and (z["bill"] > 0).all()
    )

    def work(u):
        check(((u >= -1) & (u < K)).all())
        used = u >= 0
        check((np.diff(used.astype(int), axis=-1) <= 0).all())
        sorted_id = np.sort(u, axis=-1)
        check(((np.diff(sorted_id, axis=-1) > 0) | (sorted_id[..., 1:] == -1)).all())
        return (z["bill"][np.arange(shape[0])[:, None, None], u] * used[..., None]).sum(2)

    check(np.array_equal(work(v), z["charge"]))
    for name in NAMES:
        j = labels.index("choose_" + name)
        check(np.array_equal(x[:, j], x[:, j + 1]) and np.array_equal(y[:, j], y[:, j + 1]))
        check(np.array_equal((v[:, j] >= 0).sum(1), z["rounds"][:, j]))
        prefix = v[:, j + 1]
        check(np.all((prefix == -1) | (prefix == np.arange(K))))
        check(np.isin((prefix >= 0).sum(1), (0, *PREFIXES)).all())
    sums = y[:, : len(EXACT) : 2].sum(-1)
    check((np.diff(sums, axis=1) >= 0).all())
    fields = {"starts", "gain", "ordered", "charge", "over", "rounds", "bill"}
    if chosen is not None:
        fields |= {"forced", "minimum", "bound"}
        j = labels.index("choose_" + chosen)
        for k in ORDERS:
            i = labels.index(k + "32")
            check(np.array_equal(x[:, i], x[:, j]) and np.array_equal(y[:, i], y[:, j]))
            check(np.array_equal(z["charge"][:, i], z["bill"].sum(1)))
            for t in range(1, K + 1):
                u = v[:, labels.index(k + str(t))]
                check((u[:, :t] == v[:, i, :t]).all() and (u[:, t:] == -1).all())
        check((v[:, labels.index("zero")] == -1).all())
        check(z["bound"].shape == (shape[0], 4) and (z["bound"] >= 0).all())
        for i, k in enumerate(("forced", "minimum")):
            check(np.array_equal(work(z[k][:, None])[:, 0, 0], z["bound"][:, i]))
        a, b = z["bound"][:, :2].T
        check((a <= b).all() and (b[:, None] <= z["charge"][:, j : j + 2, 0]).all())
    check(set(z) == fields)
