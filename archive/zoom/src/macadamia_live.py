"""Independent fixed actions and mixtures with charged source generation."""

from dataclasses import dataclass
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from . import aperture, cashew_record, fir_device, gather_model
from . import macadamia as m
from .beacon import full_fees
from .cashew_read import quotes, solve
from .guten import check
from .lens import Reply
from .macadamia_work import TRIALS, dispatch, program, verify
from .mango import compare
from .mango_replay import quoted
from .native import extension
from .nearby import design
from .net import Net
from .overtake import Reader
from .pansy import PRODUCT
from .pine_reader import restore
from .queue_live import check_text, now
from .rank_forecast import opening
from .rescue import Mixed
from .sumac_data import Memory, Tokens
from .yew import Work, convert, memory
from .yew_reader import Offers


@dataclass
class Assets:
    base: object
    adapted: object
    box: object

    @classmethod
    def load(cls, model, reader):
        base = cashew_record.Assets.load(model, reader)
        net = Net("reader")
        restore(net, False)
        mx.eval(net.w)
        return cls(base, net, gather_model.Models("box"))


class Hidden:
    def __init__(self):
        self.hidden = []

    def document(self, mid):
        self.hidden.append(np.array(mid))
        return mid[:, :, :96]


def context(index, page):
    """Acquire each requested document state once. Charge a new document encoder pass."""
    doc, back = np.unique(page, return_inverse=True)
    head = Hidden()
    bank = aperture.encode(index.encoder, head, [index.pages[k] for k in doc], "doc", batch=24)
    z = Tokens(
        cashew_record.unpack(head.hidden, bank.ptr), bank.token, bank.ptr, bank.pooled.astype("f2")
    )
    z.verify()
    check(all(np.array_equal(bank.ids(i), index.docs.ids(j)) for i, j in enumerate(doc)))
    return z, back


def build(path, assets, docs, mode):
    if mode == "eager":
        return cashew_record.create(path, assets.base.nets, docs)
    check(mode in ("demand", "plain"))
    index, secondary, setup = fir_device.create(path, assets.base.nets, docs, "overlap")
    return cashew_record.Record(index, secondary, None), dict(setup, context_bytes=0)


@dataclass
class Prepared:
    record: object
    index: object
    state: object
    reader: object
    linear: object
    plan: np.ndarray
    keys: dict
    pooled: list

    @property
    def ids(self):
        return self.state.search.ids

    @property
    def y(self):
        return self.state.search.fields

    @classmethod
    def make(cls, name, record, assets, questions):
        plan = program(name, len(questions))
        index = record.index
        compact = np.isin(plan, m.COMPACT).any()
        tap = cashew_record.Query(index) if compact else index
        models = assets.base.models
        state = fir_device.run(tap, record.secondary, questions, models["projection"], "parallel")
        y = state.search.fields
        order = opening(y)
        boxes = rich = weak = reader = None
        if np.isin(plan, (m.SAFE, m.BOX)).any():
            boxes = assets.box.observe(y, state.words, state.field, design(y, state.bag)).values[
                "source"
            ]
        if np.isin(plan, (m.ONE, m.PRODUCT, m.HALF, *m.CONDITIONAL)).any():
            r = models["rich"].observe(y, state.words, state.field, design(y, state.bag))
            rich = r.values["source"]
            if np.isin(plan, (m.HALF, *m.CONDITIONAL)).any():
                w = models["weak"].observe(y, state.bag, state.field)
                weak = w.source
                if np.isin(plan, m.CONDITIONAL).any():
                    reader = Reader(Mixed(r, w, 0.75, 1.0), assets.base.calibration.law)
        keys = dispatch(plan, boxes, rich, weak, order)
        if reader is not None:
            rows = np.isin(plan, m.CONDITIONAL)
            check(np.array_equal(keys["p"][rows], reader.p[rows]))
        if keys["needed"].any():
            linear = memory(state, index.docs, record.secondary)
        else:
            words = state.words
            linear = SimpleNamespace(
                dp=words.dp, qp=words.qp, word=words.question, token=words.document
            )
        return cls(record, index, state, reader, linear, plan, keys, tap.blocks if compact else [])


def propose(p, assets):
    n = len(p.plan)
    i = np.flatnonzero(p.keys["needed"])
    slots = np.full((n, 2), -1, int)
    reliability = np.zeros(n)
    costs = dict(compact=len(i), unique_docs=0, rebuilt=0, positions=0, padded=0)
    if not len(i):
        return slots, reliability, costs
    leader = p.keys["lead"][i]
    work = Work.make(p.linear, p.ids, i, leader)
    first = Offers.make(work, assets.base.maple)
    logp = np.log(np.maximum(1.0e-30, first.pred[:, :2].astype("d")))
    q = Tokens(
        p.state.search.code, p.state.words.question, p.state.words.qp, np.concatenate(p.pooled)
    )
    q.verify()
    if p.record.hidden is not None:
        d, page = p.record.hidden, work.page
    else:
        d, page = context(p.index, work.page)
        costs["rebuilt"] = len(d.ptr) - 1
    logits, _, padded = solve(Memory(q, d), i, page, first.ptr, assets.base.sumac)
    loc = p.y["head"][i, leader, :2].astype("i")
    z = compare(logp, logits, first.ptr, loc)
    slots[i] = quotes(z[:, PRODUCT : PRODUCT + 1], p.linear.dp[work.page], p.index.docs.spans)[:, 0]
    reliability[i] = z[:, PRODUCT, 5:7].min(1)
    costs.update(positions=int(work.d.sum()), padded=padded, unique_docs=len(np.unique(work.page)))
    return slots, reliability, costs


def full(work, net, score_index):
    """A full prediction. Retain the logits just when a closing rule uses them."""
    n = len(work.q)
    padded = 0
    guess = np.zeros((n, 6), "f")
    cert = np.zeros(n)
    for ix in work.chunks():
        pack = work.packet(ix)
        z = net.predict(pack.ids, pack.types)
        guess[ix] = pack.choose(z, ranks=work.rank[ix])
        padded += pack.ids.size
        sub = np.flatnonzero(score_index[ix] > 0)
        if len(sub):
            take = ix[sub]
            ptr = np.r_[0, np.cumsum(work.d[take] + 1)]
            y = np.empty((ptr[-1], 2), "f")
            y[ptr[:-1]] = z[sub, 0]
            a, b = np.nonzero(pack.doc[sub])
            y[ptr[a] + b - pack.begin[sub[a]] + 1] = z[sub[a], b]
            r = extension("mint").risk(ptr, y, guess[take])
            cert[take] = r[np.arange(len(take)), score_index[take]]
    check(np.isfinite(guess).all() and (cert >= 0).all() and (cert <= 1).all())
    return guess, cert, padded


class Payments:
    def __init__(self, p, assets):
        self.p = p
        self.nets = (p.index.model, assets.adapted)
        self.raw = np.zeros((len(p.plan), 2, 7))
        self.order = np.full(self.raw.shape[:2], -1, int)
        self.cert = np.zeros(len(p.plan))
        self.padded = 0
        self.cost = full_fees(p.y)
        self.batches = 0

    def purchase(self, i, j, k):
        p = self.p
        check(len(i) == len(np.unique(i)) and len(j) == len(i) and k in (0, 1))
        check((j >= 0).all() and (j < 8).all() and (self.order[i] == j[:, None]).sum() == 0)
        check((self.order[i, k] == -1).all())
        if k:
            check((self.order[i, 0] >= 0).all())
        self.order[i, k] = j
        for net_id, net in enumerate(self.nets):
            a = i[p.keys["network"][i] == net_id]
            if not len(a):
                continue
            b = self.order[a, k]
            w = Work.make(p.linear, p.ids, a, b)
            risk = np.where(
                p.plan[a] == m.SPLIT, 4, np.where((p.plan[a] == m.PEAK) & p.keys["needed"][a], 1, 0)
            )
            guess, cert, padded = full(w, net, risk)
            raw = convert(w, guess, p.index.docs.spans, p.index.pages)
            check(np.array_equal(raw[:, 6], self.cost[a, b]))
            self.raw[a, k] = raw
            if k == 0:
                self.cert[a] = cert
            self.padded += padded
            self.batches += (len(w.q) + 31) // 32

    def read(self):
        p = self.p
        i = np.flatnonzero(p.keys["level"] > 0)
        self.purchase(i, p.keys["request"][i, 0], 0)
        i = np.flatnonzero(p.keys["level"] == 2)
        if len(i):
            active = i[p.plan[i] == m.SECOND]
            j = p.keys["request"][i, 1].copy()
            if len(active):
                j[p.plan[i] == m.SECOND] = m.second(
                    p.reader, active, self.order[active, 0], self.raw[active, 0]
                )
            self.purchase(i, j, 1)
        return self


def conclude(p, buy, compact, reliability, tokenize):
    plan = p.plan
    choice = np.where(plan == m.PRODUCT, 2, 0)
    i = np.where(p.keys["level"] == 2)[0]
    if len(i):
        j, k = buy.order[i].T
        first = m.best(p.y["prior"], i, j, k, buy.raw[i, 0], buy.raw[i, 1])
        choice[i] = np.where(first, 0, 1)

    def literal(i, j, pos):
        return [
            p.index.pages[d][a:b] for d, (a, b) in zip(p.ids[i, j], pos.astype(int), strict=True)
        ]

    for key in (m.PEAK, m.SPLIT):
        i = np.flatnonzero((plan == key) & p.keys["needed"])
        if not len(i):
            continue
        lead = p.keys["lead"][i]
        j = buy.order[i, 0]
        x = buy.raw[i, 0]
        rich = p.reader.x.rich.after(i, j, x)
        weak = p.reader.x.weak.after(i, j, x) if key == m.SPLIT else None
        same = m.shared(literal(i, j, x[:, :2]), literal(i, lead, compact[i]), tokenize)
        picked = m.return_rule(
            key,
            p.keys["p"][i],
            p.reader.locator[i],
            j,
            rich,
            weak,
            buy.cert[i],
            reliability[i],
            same,
        )
        choice[i] = np.where(picked, 0, 2)
    return choice


def deliver(p, buy, compact, choice):
    n = len(p.plan)
    i = np.arange(n)
    lead = p.keys["lead"]
    slot = np.minimum(choice, 1)
    selected = np.where(choice == 2, lead, buy.order[i, slot])
    positions = np.where((choice == 2)[:, None], compact, buy.raw[i, slot, :2]).astype(int)
    depth = (buy.order >= 0).sum(1)
    bill = buy.raw[:, :, 6].sum(1).astype(int)
    verify(p.plan, p.keys, buy.order, positions, depth, choice)
    answers = []
    for r, j in enumerate(selected):
        page = int(p.ids[r, j])
        left, right = quoted(p.index.pages, page, *map(int, positions[r]))
        text = p.index.pages[page][left:right]
        level = "compact" if choice[r] == 2 else "full"
        answers.append(
            Reply(text, page, left, right, int(depth[r]), int(bill[r]), level, int(j) + 1)
        )
    tags = check_text(p.index, answers, p.ids)
    check(np.array_equal(tags[:, 3], p.keys["level"]))
    check(int(tags[:, 4].sum()) <= buy.padded)
    return answers, tags


def serve(name, mode, record, assets, questions, tokenize):
    check((name, mode) in TRIALS)
    start = now()
    p = Prepared.make(name, record, assets, questions)
    prepared = now()
    compact, reliability, stats = propose(p, assets)
    proposed = now()
    buy = Payments(p, assets).read()
    paid = now()
    pick = conclude(p, buy, compact, reliability, tokenize)
    replies, tags = deliver(p, buy, compact, pick)
    done = now()
    metrics = dict(
        policy=name,
        mode=mode,
        n=len(replies),
        reads=int(tags[:, 3].sum()),
        batches=buy.batches,
        full_tokens=int(tags[:, 4].sum()),
        full_padded=buy.padded,
        **stats,
        returned=int((pick == 2).sum()),
        search=prepared - start,
        proposal=proposed - prepared,
        full=paid - proposed,
        closing=done - paid,
        service=done - start,
    )
    trace = dict(
        ids=p.ids,
        plan=p.plan,
        **p.keys,
        tags=tags,
        choice=pick,
        order=buy.order,
        raw=buy.raw,
        reliability=reliability,
        compact=compact,
        peak=buy.cert,
    )
    return replies, trace, metrics
