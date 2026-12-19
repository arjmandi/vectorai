"""Real, fully paid verification. Reconsider every address after one full reply."""

import numpy as np

from . import aperture
from .focus_run import quotations
from .focus_service import format_replies
from .lens import answer, complete
from .paid_spans import Ledger, visible
from .rank_forecast import budget, direct, law, opening, trees


class Reopen:
    def __init__(self, reader, cfg, net=None, teacher=None, batch=32):
        self.reader = reader
        self.options = cfg["reopen"]
        self.net = net
        self.teacher = teacher
        self.batch = batch

    def read(self, requests, tick):
        net = self.reader
        q, ids, prior = net.retrieve(requests, True)
        d = net.docs
        n = len(ids)
        rows = np.arange(n)
        k = self.options
        rule = k["rule"]
        cap = k["cap"]
        tick("retrieve")
        x, _ = aperture.predict(net.head, q, d, ids, full=False)
        a = visible(q, d, ids, prior, x)
        order = opening(a)
        tick("pointer")
        pad = []

        def ask(i, j, w):
            assert (w == 4).all()
            tick("decision")
            pairs = [
                complete(q.ids(r), d.ids(ids[r, s]), ids[r, s], s)
                for r, s in zip(i, j, strict=True)
            ]
            size = np.array([len(row[0]) for row in pairs])
            tick("packing")
            raw = answer(net.model, pairs, self.batch)
            tick("reader")
            # Accounting is for the same stable size-based packing in lens.answer.
            lengths = np.sort(size)
            pad.append(
                sum(
                    int((lengths[h : h + self.batch][-1] + 7) // 8)
                    * 8
                    * len(lengths[h : h + self.batch])
                    for h in range(0, len(lengths), self.batch)
                )
            )
            return quotations(d, ids[i, j], raw, j), size

        ledger = Ledger(a, 384 * cap, ask)
        if rule == "exhaustive":
            ledger.purchase(np.full(ids.shape, 4, "i"))
        else:
            intro = np.zeros(ids.shape, "i")
            first = order[:, 0]
            intro[rows, first] = 4
            ledger.purchase(intro)
            reply = ledger.reply[rows, first]
            if self.net is not None:
                v = trees(a, order, reply, {rule: self.net})[rule]
            elif self.teacher is not None:
                col, level = k["axis"]
                y, _ = law(a, order, reply, self.teacher, col > 0)
                v = y[:, :, col, level]
            else:
                v = direct(a, order, reply)[rule]
            tick("prediction")
            if k.get("fixed", False):
                priority = v.copy()
                priority[rows, first] = np.inf
                active = (
                    np.argsort(np.argsort(-priority, axis=1, kind="stable"), axis=1, kind="stable")
                    < cap
                )
                if k["weight"]:
                    raise ValueError("Fixed live controls use the unweighted selector")
            else:
                active = budget(v, order, k["weight"], cap, [rows])
            ledger.purchase(np.where(active & (intro == 0), 4, 0).astype("i"))
        if ledger.order.astype(bool).sum() != int(np.floor(cap * n)):
            raise ArithmeticError("Wrong number of actual reads")
        scores = (
            prior
            + k["z"] * (ledger.reply[:, :, 2] - 0.5 * ledger.reply[:, :, 3])
            + k["u"] * x[:, :, 2]
        )
        pick = np.where(ledger.order, scores, -np.inf).argmax(1)
        result = ledger.finish(a, pick, np.full(n, 4, "i"))
        tick("decision")
        output = format_replies(net, ids, result)
        cost = dict(
            addresses=n * 8,
            scanned=int(a["lengths"].sum()),
            waves=result.rounds,
            secondary=int(result.second.sum()),
            free=0,
            raw=int(result.tokens.sum()),
            padded=sum(pad),
            pairs=int(result.visits.sum()),
        )
        tick("format")
        return output, cost
