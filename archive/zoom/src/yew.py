"""Development queues and original-coordinate bills for shortened paid reads."""

from dataclasses import dataclass

import numpy as np

from .data import CACHE, key
from .maple_data import Memory
from .pine import FRACTIONS, MAIN, Layout, predict, visible
from .rowan import Input, check

HOME = CACHE / "yew"
SPLITS = ("tune", "check")
METHODS = (
    ("original", 1.0),
    ("adapted", 1.0),
    *((MAIN, f) for f in FRACTIONS),
    *((m, f) for m in ("matched", "window", "uniform") for f in (0.25, 0.5)),
)
FEE = ("first", "last", "token_layers", "attention_pairs", "padded_layers", "padded_pairs")
WAVE = 32


def ordered(name, ids, queries, n=2048):
    check(name in SPLITS and len(ids) == len(queries) and len(ids) == len(set(ids)))
    prefix = "rowan." if name == "tune" else "maple."
    blocked = set(
        queries[i] for i in sorted(range(len(ids)), key=lambda i: key(prefix + ids[i]))[:1024]
    )
    used = blocked.copy()
    idx = []
    for i in sorted(range(len(ids)), key=lambda i: key("yew." + ids[i])):
        if queries[i] not in used:
            idx.append(i)
            used.add(queries[i])
            if len(idx) == n:
                break
    check(n > 0 and len(idx) == n and len(used) == len(blocked) + n)
    return np.array(idx, int)


def memory(state, doc, secondary):
    w = state.words
    s = state.search
    t = state.terms
    d = np.concatenate((np.asarray(doc.code), secondary.astype("f2")), axis=1)
    check(
        s.code.shape == (w.qp[-1], 384)
        and d.shape == (w.dp[-1], 160)
        and doc.token.shape == (len(d),)
        and np.array_equal(doc.token, w.document)
        and t.q.shape == (len(s.code), 64)
        and t.g.shape == (len(s.code),)
    )
    return Memory(s.code, w.question, w.qp, t.q.astype("f2"), t.g.astype("f2"), d, w.document, w.dp)


@dataclass
class Work:
    bank: Memory
    ask: np.ndarray
    page: np.ndarray
    rank: np.ndarray
    q: np.ndarray
    d: np.ndarray

    @classmethod
    def make(cls, bank, ids, i, j):
        check(
            i.ndim == 1
            and i.shape == j.shape
            and len(i) > 0
            and ids.ndim == 2
            and ids.shape[1] == 8
            and i.dtype.kind in "iu"
            and j.dtype.kind in "iu"
            and i.min() >= 0
            and i.max() < len(ids)
            and j.min() >= 0
            and j.max() < 8
            and len(bank.qp) == len(ids) + 1
        )
        page = ids[i, j]
        check(page.min() >= 0 and page.max() < len(bank.dp) - 1)
        q = np.diff(bank.qp)[i]
        d = np.minimum(np.diff(bank.dp)[page], 381 - q)
        check(q.min() > 0 and d.min() > 0 and np.all(q + d + 3 <= 384))
        return cls(bank, i, page, j, q, d)

    def packet(self, ix):
        q, d = self.q[ix], self.d[ix]
        sizes = q + d + 3
        w = 8 * ((int(sizes.max()) + 7) // 8)
        row = np.arange(w)[None, :]
        ids = np.zeros((len(ix), w), "i")
        types = ((row >= q[:, None] + 2) & (row < sizes[:, None])).astype("i")
        ids[:, 0] = 101
        z = np.arange(len(ix))
        ids[z, q + 1] = 102
        ids[z, sizes - 1] = 102
        i, j = np.nonzero(np.arange(q.max()) < q[:, None])
        ids[i, j + 1] = self.bank.word[self.bank.qp[self.ask[ix[i]]] + j]
        i, j = np.nonzero(np.arange(d.max()) < d[:, None])
        ids[i, j + q[i] + 2] = self.bank.token[self.bank.dp[self.page[ix[i]]] + j]
        check(np.array_equal((ids != 0).sum(1), sizes))
        return Input(ids, types, q, d)

    def chunks(self, size=WAVE):
        check(isinstance(size, int) and size > 0)
        order = np.argsort(self.q + self.d, kind="stable")
        for a in range(0, len(order), size):
            yield order[a : a + size]

    def arrays(self, ix):
        return self.bank.inputs(self.ask[ix], self.page[ix])

    def full(self):
        return self.q + self.d + 3

    def audit(self, paid, method, rate):
        check(
            paid.shape == (len(self.q), len(FEE))
            and paid.dtype.kind in "iu"
            and (method, rate) in METHODS
            and (paid > 0).all()
        )
        a, b, units, pairs, pad, padpairs = paid.T
        check(
            (a <= self.full()).all()
            and (a >= b).all()
            and (b >= self.q + 4).all()
            and np.array_equal(units, 12 * (self.q + 3 + np.ceil(self.d * rate).astype(int)))
            and np.array_equal(units, 6 * (a + b))
            and np.array_equal(pairs, 6 * (a * a + b * b))
        )
        for ix in self.chunks():
            p, r = (8 * ((int(t[ix].max()) + 7) // 8) for t in (a, b))
            check((pad[ix] == 6 * (p + r)).all() and (padpairs[ix] == 6 * (p * p + r * r)).all())


def planning(pack, y, method, rate):
    check((method, rate) in METHODS)
    cost = (
        (2 * visible(pack.length)).astype("i1")
        if rate == 1
        else predict(y, pack.length, method, rate)
    )
    policy = Layout.make(pack, cost)
    bills = policy.bill()
    return policy, np.column_stack([bills[k] for k in FEE])


def price(paid):
    check(paid.ndim == 2 and paid.shape[1] == len(FEE))
    return dict(zip(FEE, paid.sum(0).tolist(), strict=True))


def convert(work, guess, offsets, text):
    """Match the original paid API. The seventh column stays a full-length counterfactual."""
    n = len(work.q)
    check(
        guess.shape == (n, 6)
        and np.isfinite(guess).all()
        and np.array_equal(guess[:, 0], work.rank)
        and np.array_equal(guess[:, 1:3], guess[:, 1:3].astype(int))
    )
    a, b = guess[:, 1:3].astype(int).T
    check((a >= 0).all() and (a < b).all() and (b <= work.d).all() and (b - a <= 30).all())
    start = work.bank.dp[work.page]
    lo = offsets[start + a, 0].astype(int)
    hi = offsets[start + b - 1, 1].astype(int)
    check(np.all(lo >= 0) and np.all(lo < hi))
    for i, j in enumerate(work.page):
        page = text[j]
        check(hi[i] <= len(page))
        while lo[i] < hi[i] and page[lo[i]].isspace():
            lo[i] += 1
        while hi[i] > lo[i] and page[hi[i] - 1].isspace():
            hi[i] -= 1
    check((lo < hi).all())
    return np.column_stack((lo, hi, guess[:, 3:], b - a, work.full())).astype(float)
