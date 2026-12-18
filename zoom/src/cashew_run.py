"""Carry only committed reads into the terminal rule. No evaluator enters this path."""

from dataclasses import dataclass

import numpy as np

from . import lens
from .amaranth import PRIMARY, Dispatch
from .cashew_read import Purchase, predict
from .guten import check
from .mango_replay import quoted
from .queue_live import check_text, now


def deliver(record, request, proposal, queue):
    chosen = queue.deliver(proposal.overlap, proposal.nonempty)
    doc = request.ids
    index = record.index
    replies = []
    for i, c in enumerate(chosen):
        if c < 8:
            check(0 <= c and queue.credit[i, c] > 0)
            k = int(c)
            a, b = queue.raw[i, c, :2]
            level = "full"
        else:
            k = int(proposal.leader[i])
            check(c == 8 and queue.credit[i, k] == 0)
            a, b = proposal.span[i]
            level = "compact"
        page = int(doc[i, k])
        left, right = quoted(index.pages, page, int(a), int(b))
        text = index.pages[page][left:right]
        visits = int(queue.depth[i])
        units = int(request.reader.cost[i, queue.credit[i] > 0].sum())
        replies.append(lens.Reply(text, page, left, right, visits, units, level, k + 1))
    rows = check_text(index, replies, doc)
    check(np.array_equal(rows[:, 3], queue.depth))
    return replies, rows, chosen


@dataclass
class Delivery:
    request: object
    proposal: object
    queue: Dispatch
    purchases: Purchase
    replies: list
    tags: np.ndarray
    chosen: np.ndarray
    metrics: dict

    def trace(self):
        p = self.proposal
        r = self.request.reader
        s = self.queue
        receipts = self.purchases
        x = dict(
            ids=self.request.ids,
            order=s.order,
            offers=p.price,
            leader=p.leader,
            chosen=self.chosen,
            endpoints=p.span,
            utility=p.utility,
            nonempty=p.nonempty,
            choices=p.choices,
            columns=p.columns,
            score=p.score,
            rank=r.locator,
            p=r.p,
            prior=r.prior,
            posterior=s.posterior,
            raw=s.raw,
            peak=s.peak,
            paid_nonempty=s.nonempty,
            price=s.price,
            credit=s.credit,
            depth=s.depth,
            sizes=np.array(s.sizes, int),
            cost=r.cost,
            tags=self.tags,
        )
        for k, name in enumerate(("asked", "ranked")):
            x[name] = (
                np.concatenate([v[k] for v in receipts.waves])
                if receipts.waves
                else np.empty(0, int)
            )
        for k in ("peak", "raw", "posterior"):
            z = x[k]
            check(np.isfinite(z[receipts.open]).all() and np.isnan(z[~receipts.open]).all())
            # Reserve finite placeholders for repeatable private archives. Visibility
            # is the positive-credit mask and is independently recoverable from order.
            x[k] = np.where(np.isfinite(z), z, 0.0)
        check(all(np.isfinite(v).all() for v in x.values()))
        return x


def serve(record, assets, questions, tokenize, budget, strategy=PRIMARY):
    start = now()
    request = record.prepare(questions, assets)
    prepared = now()
    proposal = predict(request, record, assets, tokenize)
    offered = now()
    purchase = Purchase(record, request, tokenize)
    queue = Dispatch(request.reader, proposal.price, strategy)
    queue.run(purchase, budget)
    decided = now()
    replies, tags, choices = deliver(record, request, proposal, queue)
    check(np.array_equal(purchase.open, queue.credit > 0))
    check(purchase.calls == int(queue.depth.sum()) <= budget)
    check(purchase.active == int(tags[:, 4].sum()))
    check(len(replies) == len(questions) == len(tags) == len(proposal.leader))
    done = now()
    metrics = dict(
        n=len(tags),
        budget=budget,
        strategy=strategy,
        reads=purchase.calls,
        rounds=len(queue.sizes),
        first=int((queue.depth > 0).sum()),
        further=int(np.maximum(0, queue.depth - 1).sum()),
        compact=len(proposal.leader),
        delivered=int((choices == 8).sum()),
        paid_pieces=purchase.active,
        paid_padded=purchase.padded,
        search=prepared - start,
        **proposal.metrics,
        proposal=offered - prepared,
        paid=purchase.elapsed,
        queue=decided - offered - purchase.elapsed,
        formatting=done - decided,
        service=done - start,
    )
    return Delivery(request, proposal, queue, purchase, replies, tags, choices, metrics)
