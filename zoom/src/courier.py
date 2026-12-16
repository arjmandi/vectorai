"""Live link from text requests to the two trained readers and back to the source."""

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from . import aperture
from .focus_run import quotations
from .focus_service import format_replies
from .lens import answer, complete
from .outside_data import WIDTHS, Frame, Text, placement, pointer
from .outside_field import Memory
from .outside_io import char_positions, estimate
from .outside_set import Study
from .paid_spans import Answers, visible
from .recheck_run import bid, serve


def short_input(q, d, ids, logs, i, j, width):
    """Selected passage features only. A supplied hint is generated for this request."""
    if width not in WIDTHS or i.shape != j.shape or ids.shape[1] != 8 or len(logs) != ids.size:
        raise ValueError("Check opening orders")
    which = ids[i, j]
    f = Frame(Text(q.token, q.ptr), Text(d.token, d.ptr), i, which, pointer(d.length[which]))
    hint = np.concatenate([logs[k] for k in 8 * i + j]).astype("f2")
    left = placement(f, hint, (width,))
    moves = np.full((len(i), len(WIDTHS)), -1, "i")
    moves[:, WIDTHS.index(width)] = left[:, 0]
    return Study(f, Memory(d.code, mx.array(hint)), moves, np.empty((len(i), 0)), None)


def charge(q, d, ids, i, j, width):
    return np.minimum(384, 3 + q.length[i] + np.minimum(width, d.length[ids[i, j]])).astype(int)


def padding(cost, batch):
    n = np.sort(np.asarray(cost))
    if n.ndim != 1 or not len(n) or n.min() < 1 or n.dtype.kind not in "iu" or batch < 1:
        raise ValueError("Check sequence lengths")
    return sum(
        int((x[-1] + 7) // 8) * 8 * len(x)
        for x in (n[k : k + batch] for k in range(0, len(n), batch))
    )


@dataclass
class Package:
    plan: object
    weights: dict
    frozen: object
    offer: object
    comparison: object


def opening(data, slots, package, batch):
    p = package.plan.probe
    count = len(data.frame.i)
    take = np.arange(count)
    mode = WIDTHS.index(p.width)
    z, padded = estimate(
        data,
        package.weights,
        package.frozen,
        "plain" if p.kind == "original" else p.kind,
        take,
        mode,
        batch_size=batch,
        stop=p.depth,
        all_exits=False,
    )
    if z.shape != (count, 1, 17):
        raise ArithmeticError("Unexpected reader output")
    v = z[:, 0]
    q, _, width = data.frame.dimensions(take, p.width)
    left = data.starts[:, mode]
    if np.any((v[:, 0] < left) | (v[:, 1] > left + width) | (v[:, 1] - v[:, 0] > 30)):
        raise ArithmeticError("Opening reply outside visible passage")
    v = v.astype("d")
    v[:, 0], v[:, 1] = char_positions(data, take, v, slots)
    if p.kind == "original":
        v[:, 5:] = 0
    return v, padded, q + width + 3


class Live:
    def __init__(self, base, package, batch=32):
        self.base, self.package, self.batch = base, package, batch
        self.latest = None

    def read(self, requests, tick):
        base, pack = self.base, self.package
        plan = pack.plan
        q, ids, prior = base.retrieve(requests, True)
        d = base.docs
        tick("retrieve")
        x, logs = aperture.predict(base.head, q, d, ids, full=True)
        a = visible(q, d, ids, prior, x)
        tick("pointer")
        books = []

        def small(i, j, p):
            if books or p != plan.probe:
                raise ArithmeticError("Opening order discrepancy")
            data = short_input(q, d, ids, logs, i, j, p.width)
            tick("packing")
            values, padded, cost = opening(data, d.spans, pack, self.batch)
            tick("probe")
            if not np.array_equal(cost, charge(q, d, ids, i, j, p.width)) or padded != padding(
                cost, self.batch
            ):
                raise ArithmeticError("Incorrect opening charges")
            books.append((i, j, values, cost, padded))
            return values, cost

        def full(i, j):
            work = [
                complete(q.ids(r), d.ids(ids[r, k]), int(ids[r, k]), int(k))
                for r, k in zip(i, j, strict=True)
            ]
            fee = np.array([len(row[0]) for row in work])
            tick("packing")
            raw = answer(base.model, work, self.batch)
            tick("reader")
            reply = quotations(d, ids[i, j], raw, j)
            if not np.array_equal(fee, charge(q, d, ids, i, j, 384)):
                raise ArithmeticError("Incorrect full charges")
            books.append((i, j, reply, fee, padding(fee, self.batch)))
            return reply, fee

        def compare(z):
            tree = pack.comparison
            if tree is None or not np.array_equal(tree.classes_, np.arange(4)):
                raise ArithmeticError("Wrong challenger model")
            return tree.predict_proba(z, thread_count=2)

        sale = serve(
            a,
            plan,
            small,
            full,
            lambda screen, task: bid(screen, task, pack.offer),
            compare,
            tick=tick,
        )
        visits = 1 + sale.visited.sum(1)
        bill = sale.initial.copy().astype(int)
        for i, _j, _, fee, _ in books[1:]:
            np.add.at(bill, i, fee)
        if not np.array_equal(sale.layers, 12 * bill - (12 - plan.probe.depth) * sale.initial):
            raise ArithmeticError("Inconsistent opening depth")
        if visits.sum() != sum(len(t[0]) for t in books) or sale.rounds != len(books):
            raise ArithmeticError("Incorrect number of observations")
        result = Answers(
            sale.pick,
            np.ones(len(ids), int),
            sale.quote[:, 0],
            sale.quote[:, 1],
            visits,
            bill,
            sale.rounds,
            sale.visited.sum(1),
        )
        replies = format_replies(base, ids, result)
        padded = sum(k[-1] for k in books)
        meter = dict(
            addresses=ids.size,
            scanned=int(a["lengths"].sum()),
            waves=len(books),
            secondary=int(sale.visited.sum()),
            raw=int(bill.sum()),
            padded=padded,
            pairs=int(visits.sum()),
            opening_tokens=int(sale.initial.sum()),
            opening_padded=books[0][-1],
            layers=int(sale.layers.sum()),
            padded_layers=12 * padded - (12 - plan.probe.depth) * books[0][-1],
            first_full=int(sale.visited[books[0][0], books[0][1]].sum()),
            last_wave=int(sale.late.sum()),
            chosen_full=int(sale.full_read.sum()),
        )
        self.latest = (ids, a, books, sale)
        tick("format")
        return replies, meter
