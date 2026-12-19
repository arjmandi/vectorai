"""Materialize only the selected paragraph for free and paid comparisons."""

from dataclasses import dataclass

import numpy as np

from .plum import BILLS, READERS
from .rowan import TEMP, check
from .yew_record import reply


def rank(state):
    from .gather_model import Models
    from .nearby import Streams, design

    b = state.work.bank
    y = state.prior
    words = Streams(b.word, b.qp, b.token, b.dp, state.ids).verify(y, state.span)
    rich = Models("field").observe(y, words, state.features, design(y, state.bag))
    p = rich.values["source"]
    p = p / np.maximum(1.0, p.sum(1, keepdims=True))
    check(p.shape == state.ids.shape and np.isfinite(p).all())
    return p.argmax(1)


@dataclass
class Offers:
    pages: np.ndarray
    paid: np.ndarray
    scores: np.ndarray
    original: np.ndarray
    span: np.ndarray
    ptr: np.ndarray

    @classmethod
    def load(cls, stage, state, docs):
        chosen = rank(state)
        ix = 8 * np.arange(len(chosen)) + chosen
        p, valid = state.inputs(ix)
        x = TEMP * np.log(np.maximum(1e-20, p[:, :, :2].astype("f")))
        n, k = valid.shape
        y = np.full((n, len(READERS), k, 2), -np.inf, "f")
        y[:, 0] = np.where(valid[:, :, None], x, -np.inf)
        original = np.zeros((n, len(READERS) - 1, 2), int)
        paid = np.zeros((n, len(READERS), 2), np.int64)
        # Replies outside ix are checked as evidence but never used to make a decision.
        for t, h in enumerate(BILLS[1:], 1):
            offer = reply(stage, h, state, docs)
            active = offer.active[ix, :k]
            _, z = offer.logits(ix, active, valid)
            y[:, t] = np.where(active[:, :, None], z, -np.inf)
            original[:, t - 1] = offer.answer[ix, 1:3]
            paid[:, t] = offer.paid[ix, 2:4]
        w = state.work
        check(np.array_equal(w.rank[ix], chosen) and p.shape == (n, k, 5))
        return cls(w.page[ix], paid, y, original, state.span, w.bank.dp)

    def batches(self, size=6):
        check(size > 0)
        for page in np.unique(self.pages):
            first, last = self.ptr[page : page + 2]
            spans = self.span[first:last]
            ix = np.flatnonzero(self.pages == page)
            for i in range(0, len(ix), size):
                rows = ix[i : i + size]
                y = self.scores[rows, :, : len(spans), :]
                if y.shape[2] < len(spans):
                    y = np.pad(
                        y,
                        ((0, 0), (0, 0), (0, len(spans) - y.shape[2]), (0, 0)),
                        constant_values=-np.inf,
                    )
                yield int(page), spans, rows, y
