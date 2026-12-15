"""Carry out the next inspection only after receiving the preceding one."""

import numpy as np

from . import aperture
from .contest_reader import SEQUENTIAL, Block, Forecasts, Policy
from .focus_run import Dispatcher
from .focus_service import Service, format_replies
from .paid_spans import Ledger, single, visible
from .queue_reader import width_input


class Check(Service):
    def __init__(self, reader, models, cfg, batch=32):
        super().__init__(reader, models, cfg, batch)
        self.policy = Policy(**cfg["inspect"])
        if self.route or self.prefix or self.rule.at:
            raise ValueError("This comparison holds the other cuts off")

    def read(self, requests, tick):
        q, ids, p = self.reader.retrieve(requests, True)
        d = self.reader.docs
        tick("retrieve")
        x, logs = aperture.predict(self.reader.head, q, d, ids, full=True)
        a = visible(q, d, ids, p, x)
        tick("pointer")
        t, cheap = single(a, self.models["single"], self.op)
        cfg = self.policy
        f = Forecasts.from_inputs(
            a,
            t,
            self.models["teacher"] if cfg.teacher else None,
            self.models["reward"] if cfg.method in SEQUENTIAL else None,
        )
        block = Block(a, t, cheap, f)
        tick("prediction")
        read = Dispatcher(q, d, ids, logs, width_input, self.forward, self.rule, self.batch, tick)
        h = Ledger(a, self.op["cap"], read)

        def buy(tasks):
            tick("decision")
            h.purchase(tasks)
            return h.reply

        r = block.read(cfg, buy)
        y = h.finish(a, r.rank, r.width)
        if not np.array_equal(np.where(r.steps > 0, t, 0), h.order):
            raise ArithmeticError("The live inspection trace is incomplete")
        tick("decision")
        replies = format_replies(self.reader, ids, y)
        costs = read.meter
        if y.visits.sum() != costs["pairs"] or y.tokens.sum() != costs["raw"]:
            raise ArithmeticError("Missing live read")
        extras = dict(
            addresses=ids.size,
            scanned=int(a["lengths"].sum()),
            waves=y.rounds,
            secondary=int(y.second.sum()),
            free=int((y.paid == 0).sum()),
            commissioned=int((t > 0).sum()),
            permitted=int(
                h.price[np.arange(len(t))[:, None], np.arange(8), np.maximum(t - 1, 0)][t > 0].sum()
            ),
        )
        extras.update(costs)
        tick("format")
        return replies, extras
