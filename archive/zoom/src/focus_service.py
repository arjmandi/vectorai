"""Read real questions with successive authorization of searches, address probes and verifications."""

import time

import numpy as np

from . import aperture, scan_device
from .focus_device import Adaptive, Forward, Future
from .focus_path import Focus
from .focus_run import Dispatcher
from .inside_service import Schedule
from .lens import Reply
from .paid_spans import process, visible
from .queue_reader import width_input
from .scan_budget import Prefix, resolve


def visible_subset(q, docs, ids, p, x, count):
    i, j = np.nonzero(np.arange(ids.shape[1])[None, :] < count[:, None])
    loc = ids[i, j]
    offset = docs.ptr[loc]
    a = offset + x[i, j, 0].astype(int)
    b = offset + x[i, j, 1].astype(int) - 1
    if np.any((a < offset) | (b < a) | (b >= docs.ptr[loc + 1])):
        raise ValueError("Invalid purchased pointer")
    starts = np.full_like(ids, -1, dtype="i")
    ends = starts.copy()
    starts[i, j] = docs.spans[a, 0]
    ends[i, j] = docs.spans[b, 1]
    return dict(
        prior=p, head=x, lengths=docs.length[ids], question=q.length, starts=starts, ends=ends
    )


def format_replies(reader, ids, y):
    output = []
    for i, j in enumerate(y.rank):
        doc = int(ids[i, j])
        a, b = int(y.left[i]), int(y.right[i])
        page = reader.pages[doc]
        if not (0 <= a < b <= len(page)):
            raise ValueError("Empty or misplaced quotation")
        while a < b and page[a].isspace():
            a += 1
        while b > a and page[b - 1].isspace():
            b -= 1
        if b <= a:
            raise ValueError("Whitespace-only quotation")
        output.append(
            Reply(
                page[a:b],
                doc,
                a,
                b,
                int(y.visits[i]),
                int(y.tokens[i]),
                "reader" if y.paid[i] else "pointer",
                int(j) + 1,
            )
        )
    return output


class Service:
    def __init__(self, reader, models, cfg, batch=32):
        self.reader, self.models = reader, models
        self.cfg, self.batch = cfg, batch
        self.op = cfg.get("op")
        self.rule = Focus(**cfg.get("cuts", {}))
        self.prefix = Prefix(**cfg["scan"]) if "scan" in cfg else None
        self.route = Schedule(**cfg["inside"]) if "inside" in cfg else None
        if self.route and self.rule.at:
            raise ValueError("Cannot simultaneously request two different continuations")
        self.forward = Future(reader.model, self.route) if self.route else Forward(reader.model)

    def read(self, requests, tick):
        if not requests:
            raise ValueError("An empty question queue cannot be timed")
        reader = self.reader
        if self.op is None:
            out = reader.read(requests, self.cfg["old"], self.batch, tick)
            use = self.cfg["kind"] != "direct"
            return out, dict(addresses=len(requests) * 8 * int(use))
        q, ids, p = reader.retrieve(requests, True)
        d = reader.docs
        k = self.op.get("k", 8)
        ids, p = ids[:, :k], p[:, :k]
        tick("retrieve")
        if self.prefix:
            count = self.prefix.get(p, d.length[ids], q.length, self.models["coef"])
            tick("preselect")
            x, logs, extra = scan_device.predict(reader.head, q, d, ids, count)
            a = visible_subset(q, d, ids, p, x, count)
        else:
            x, logs = aperture.predict(reader.head, q, d, ids, full=True)
            a = visible(q, d, ids, p, x)
            extra = dict(addresses=ids.size, scanned=int(a["lengths"].sum()))
        tick("pointer")
        if self.route:
            read = Adaptive(q, d, ids, logs, width_input, self.forward, x, self.batch, tick)
        else:
            read = Dispatcher(
                q, d, ids, logs, width_input, self.forward, self.rule, self.batch, tick
            )
        if self.prefix:
            y = resolve(a, count, self.op, self.models, read)
        else:
            y = process(a, self.op, self.models, read)
        tick("decision")
        replies = format_replies(reader, ids, y)
        costs = read.meter
        if (
            y.tokens.sum() != costs["raw"]
            or y.tokens.sum() > len(q.ptr[:-1]) * self.op["cap"]
            or y.visits.sum() != costs["pairs"]
        ):
            raise ArithmeticError("Incomplete verification price")
        extra.update(costs)
        extra.update(waves=y.rounds, secondary=int(y.second.sum()), free=int((y.paid == 0).sum()))
        tick("format")
        return replies, extra


def serve(service, qs, sync):
    # All asynchronous device work must finish in the timed interval. Internal CPU phase marks
    # are diagnostic. Only the time of the entire call is fenced at both ends.
    start = sync()
    stages = {}
    previous = start

    def tick(name):
        nonlocal previous
        t = time.perf_counter()
        stages[name] = stages.get(name, 0.0) + t - previous
        previous = t

    results, extra = service.read(qs, tick)
    t = sync()
    stages["wait"] = t - previous
    if abs(sum(stages.values()) - (t - start)) > 1.0e-7:
        raise ArithmeticError("Broken timeline")
    return results, dict(
        seconds=t - start,
        reads=sum(r.visits for r in results),
        tokens=sum(r.tokens for r in results),
        **extra,
        **{f"time_{k}": v for k, v in stages.items()},
    )
