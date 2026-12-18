"""Two compact forecasts at a single address. Expensive reading is an explicit callback."""

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from . import cherry, mango
from .amaranth import Reply
from .guten import check
from .native import extension
from .pansy import PRODUCT
from .papaya_order import prob
from .queue_live import now
from .sumac_net import inputs
from .yew import Work, convert
from .yew_reader import Offers


def solve(memory, ask, doc, ptr, model):
    """Use only the nominated addresses, with all real tokens and no precomputed answers."""
    _, length = memory.lengths(ask, doc)
    check(np.array_equal(length, np.diff(ptr)))
    order = np.lexsort((doc, ask, length))
    y = np.full((ptr[-1], 2), np.nan, "f")
    utility = np.full(len(ask), np.nan, "f")
    padded = 0
    for start in range(0, len(order), 128):
        ix = order[start : start + 128]
        x = memory.inputs(ask[ix], doc[ix])
        a, b = model(*inputs(x))
        mx.eval(a, b)
        valid = x[-2]
        y[mango.ranges(ptr, ix)] = np.asarray(a[:, :, :2])[valid]
        utility[ix] = np.asarray(b)
        padded += valid.size
    check(np.isfinite(y).all() and np.isfinite(utility).all())
    return y, utility, padded


def quotes(choices, starts, spans):
    values = choices[:, :, :2]
    a, b = values.astype(int).transpose(2, 0, 1)
    check(
        np.array_equal(values, values.astype(int))
        and (b > a).all()
        and (a >= 0).all()
        and (b - a <= 30).all()
    )
    lo = spans[starts[:, None] + a, 0]
    hi = spans[starts[:, None] + b - 1, 1]
    check((lo >= 0).all() and (hi > lo).all())
    return np.stack([lo, hi], axis=-1)


@dataclass
class Proposal:
    leader: np.ndarray
    page: np.ndarray
    offsets: np.ndarray
    nonempty: np.ndarray
    choices: np.ndarray
    utility: np.ndarray
    columns: np.ndarray
    score: np.ndarray
    price: np.ndarray
    metrics: dict

    @property
    def overlap(self):
        return self.choices[:, PRODUCT, 5:7].min(1)

    @property
    def span(self):
        return self.offsets[:, PRODUCT]


def predict(request, record, assets, tokenize):
    begin = now()
    reader = request.reader
    leader = cherry.compact(reader.p)
    i = np.arange(len(leader))
    work = Work.make(request.linear, request.ids, i, leader)
    first = Offers.make(work, assets.maple)
    logp = np.log(np.maximum(1e-30, first.pred[:, :2].astype("d")))
    second = now()
    logits, utility, padded = solve(request.contextual, i, work.page, first.ptr, assets.sumac)
    solved = now()
    locator = reader.y["head"][i, leader, :2].astype("i")
    available = reader.y["lengths"][i, leader]
    check(np.array_equal(np.minimum(available, 381 - work.q), work.d))
    choices = mango.compare(logp, logits, first.ptr, locator)
    check((choices[:, :-1, 1] <= work.d[:, None]).all() and (choices[:, -1, 1] <= available).all())
    pos = quotes(choices, request.linear.dp[work.page], record.index.docs.spans)
    pages = record.index.pages
    decoded = now()

    def words(j, k):
        lo, hi = pos[j, k]
        return tuple(tokenize(pages[work.page[j]][lo:hi]))

    front = cherry.basic(
        reader.y,
        reader.locator,
        reader.p,
        prob(reader.x.rich.values["source"]),
        prob(reader.x.weak.source),
    )
    x = cherry.local(front, choices, utility, words)
    score = assets.calibration.fit.apply(x)
    price = cherry.bid(score)
    valid = np.array([bool(words(j, PRODUCT)) for j in i], bool)
    result = dict(
        maple=second - begin,
        sumac=solved - second,
        decode=decoded - solved,
        opening=now() - decoded,
        pieces=int(first.ptr[-1]),
        questions=int(work.q.sum()),
        pad_sumac=padded,
    )
    return Proposal(leader, work.page, pos, valid, choices, utility, x, score, price, result)


def extract(work, net):
    """Recover the same logits used for decoding the span in each full read."""
    n = len(work.ask)
    ptr = np.r_[0, np.cumsum(work.d + 1)]
    points = np.full((ptr[-1], 2), np.nan, "f")
    guess = np.full((n, 6), np.nan, "f")
    padded = 0
    length = 0
    for ix in work.chunks():
        pack = work.packet(ix)
        z = net.predict(pack.ids, pack.types)
        guess[ix] = pack.choose(z, ranks=work.rank[ix])
        points[ptr[ix]] = z[:, 0]
        u, v = np.nonzero(pack.doc)
        points[ptr[ix[u]] + v - pack.begin[u] + 1] = z[u, v]
        padded += pack.ids.size
        length += int(pack.bill.sum())
    check(
        length == int(work.full().sum()) and np.isfinite(points).all() and np.isfinite(guess).all()
    )
    peak = extension("mint").risk(ptr, points, guess)[:, 1]
    return guess, peak, padded, length


class Purchase:
    def __init__(self, record, request, tokenize):
        self.record = record
        self.request = request
        self.tokenize = tokenize
        self.padded = 0
        self.active = 0
        self.elapsed = 0.0
        self.calls = 0
        self.open = np.zeros(request.ids.shape, bool)
        self.waves = []

    def __call__(self, i, j):
        start = now()
        check(len(np.unique(i)) == len(i) and not self.open[i, j].any())
        w = Work.make(self.request.linear, self.request.ids, i, j)
        active = self.record.index
        guess, peak, padded, fee = extract(w, active.model)
        raw = convert(w, guess, active.docs.spans, active.pages)
        nonempty = np.asarray(
            [
                bool(self.tokenize(active.pages[k][int(a) : int(b)]))
                for k, (a, b) in zip(w.page, raw[:, :2], strict=True)
            ],
            bool,
        )
        reply = Reply(raw, peak, nonempty)
        reply.audit(self.request.reader.cost[i, j])
        self.open[i, j] = True
        self.padded += padded
        self.active += fee
        self.calls += len(i)
        self.waves.append((i.copy(), j.copy()))
        self.elapsed += now() - start
        return reply
