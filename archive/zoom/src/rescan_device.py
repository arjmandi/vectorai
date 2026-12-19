"""Emit missing predictions in a second batch, sharing source and query projections with the first."""

import mlx.core as mx
import numpy as np

from .address_kernel import kernel
from .aperture import lookup
from .focus_device import Adaptive
from .focus_run import Dispatcher
from .focus_service import Service, format_replies, visible_subset
from .queue_reader import width_input
from .scan_budget import resolve
from .scan_return import Resume


def sequential(head, q, d, ids, p, rule, models, tick, batch=128):
    n, k = ids.shape
    if k != 8 or p.shape != ids.shape or len(q.ptr) != n + 1 or batch <= 0:
        raise ValueError("Check second stage shapes")
    x, query, mask = lookup(q, np.arange(n))
    qi = head.query(x, mask, mx.array(q.ref))
    length = d.length[ids]
    question = q.length
    logits = np.full((n, k, 6), np.nan)
    returned = np.zeros_like(ids, bool)
    states = [None] * (n * k)
    padded = 0
    index = np.arange(k)[None, :]
    effort = []

    def visit(active):
        nonlocal padded
        i, j = np.nonzero(active)
        terms = length[i, j]
        if np.any(returned[i, j]):
            raise ValueError("Duplicate purchase")
        order = np.argsort(terms, kind="stable")
        for start in range(0, len(order), batch):
            sel = order[start : start + batch]
            a, b = i[sel], j[sel]
            article, name, ok = lookup(d, ids[a, b])
            target = mx.array(a.astype("i"))
            out = head.forward(
                [v[target] for v in qi], query[target], mask[target], article, name, ok
            )
            value = np.array(out.astype(mx.float32))
            logits[a, b] = kernel().anchors(value, terms[sel], 30)
            for s, (u, v) in enumerate(zip(a, b, strict=True)):
                states[u * k + v] = value[s, : length[u, v]].copy()
            padded += value.shape[0] * value.shape[1]
        returned[i, j] = True
        effort.append(int(len(terms)))

    visit(np.broadcast_to(index < rule.start, (n, k)))
    tick("pointer")
    count = rule.get(p, length, question, logits, models)
    tick("preselect")
    expected = index < count[:, None]
    visit(expected & ~returned)
    if not np.array_equal(expected, returned) or not np.isfinite(logits[expected]).all():
        raise ValueError("Missing or unexpected forecast")
    return (
        logits,
        states,
        count,
        dict(
            addresses=int(expected.sum()),
            scanned=int(length[expected].sum()),
            scan_padded=padded,
            pilot_scans=effort[0],
            followup_scans=effort[1],
        ),
    )


class Reopen(Service):
    def __init__(self, reader, models, cfg, batch=32):
        super().__init__(reader, models, cfg, batch)
        self.resume = Resume(**cfg["resume"])

    def read(self, requests, tick):
        reader = self.reader
        q, ids, p = reader.retrieve(requests, True)
        d = reader.docs
        tick("retrieve")
        x, logs, count, extra = sequential(
            reader.head, q, d, ids, p, self.resume, self.models["update"], tick
        )
        a = visible_subset(q, d, ids, p, x, count)
        tick("pointer")
        if self.route:
            read = Adaptive(
                q, d, ids, logs, width_input, self.forward, np.nan_to_num(x), self.batch, tick
            )
        else:
            read = Dispatcher(
                q, d, ids, logs, width_input, self.forward, self.rule, self.batch, tick
            )
        y = resolve(a, count, self.op, self.models, read)
        tick("decision")
        replies = format_replies(reader, ids, y)
        costs = read.meter
        if (
            y.tokens.sum() != costs["raw"]
            or y.tokens.sum() > len(requests) * self.op["cap"]
            or y.visits.sum() != costs["pairs"]
            or extra["addresses"] != count.sum()
        ):
            raise ArithmeticError("Incorrect authorization or prices")
        extra.update(costs)
        extra.update(waves=y.rounds, secondary=int(y.second.sum()), free=int((y.paid == 0).sum()))
        tick("format")
        return replies, extra
