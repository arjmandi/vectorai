"""Live Apple service, including tokenization, pointers and all revisited passages."""

import numpy as np

from . import aperture
from .focus_run import inputs, quotations
from .focus_service import format_replies
from .lens import answer
from .paid_spans import visible
from .queue_reader import width_input
from .recovery_service import serve


class RecoveryReader:
    def __init__(self, base, policy, models, batch=32):
        self.base = base
        self.policy = policy
        self.models = models
        self.batch = batch
        self.latest = None

    def read(self, requests, tick):
        base = self.base
        q, ids, prior = base.retrieve(requests, True)
        d = base.docs
        tick("retrieve")
        x, logs = aperture.predict(base.head, q, d, ids, full=True)
        a = visible(q, d, ids, prior, x)
        tick("pointer")
        pad = []

        def purchase(i, j, w):
            pairs, _ = inputs(q, d, ids, logs, i, j, w, width_input)
            price = np.array([len(row[0]) for row in pairs])
            tick("packing")
            raw = answer(base.model, pairs, self.batch)
            tick("reader")
            lengths = np.sort(price)
            pad.append(
                sum(
                    int((lengths[h : h + self.batch][-1] + 7) // 8)
                    * 8
                    * len(lengths[h : h + self.batch])
                    for h in range(0, len(lengths), self.batch)
                )
            )
            return quotations(d, ids[i, j], raw, j), price

        calls = serve(a, self.policy, self.models, purchase, tick)
        result = calls.answer
        replies = format_replies(base, ids, result)
        cost = dict(
            addresses=ids.size,
            scanned=int(a["lengths"].sum()),
            waves=result.rounds,
            secondary=int(result.second.sum()),
            free=int((result.paid == 0).sum()),
            raw=int(result.tokens.sum()),
            padded=sum(pad),
            pairs=int(result.visits.sum()),
            reread=int(calls.repeated.sum()),
            repeated_tokens=calls.cost_return,
            opening_tokens=calls.cost_first,
        )
        self.latest = (ids, calls)
        tick("format")
        return replies, cost
