"""Materialize reusable document vectors on demand. No scores precomputed for future questions."""

from dataclasses import dataclass

import numpy as np
import orjson

from .acquire_plan import Offers, fees
from .acquire_rank import TOP, combine, expensive, lexical
from .guide_rank import channel, contrast, describe, guides
from .native import extension
from .shelf import Store, design
from .whole_rank import calc, intercept


@dataclass
class Segment:
    ids: np.ndarray
    payload: Store

    @classmethod
    def create(cls, ids, rows):
        ids = np.asarray(ids, dtype="i8")
        payload = Store.from_rows(rows)
        if (
            ids.ndim != 1
            or len(ids) != len(payload.ptr) - 1
            or not ids.size
            or ids.min() < 0
            or np.unique(ids).size != len(ids)
        ):
            raise ValueError("Invalid address map")
        return cls(ids, payload)


class Index:
    def __init__(self, n):
        self.parts = []
        self.paid = np.zeros(n, bool)
        self.slot = np.full(n, -1, dtype="i8")
        self.offset = np.full(n, -1, dtype="i8")
        self.tokens = np.zeros(n, dtype="i8")

    def add(self, segment):
        ids = segment.ids
        if ids.min() < 0 or ids.max() >= len(self.paid) or self.paid[ids].any():
            raise ValueError("Duplicate or unknown passage")
        self.paid[ids] = True
        self.slot[ids] = len(self.parts)
        self.offset[ids] = np.arange(len(ids))
        self.tokens[ids] = np.diff(segment.payload.ptr)
        self.parts.append(segment)

    def read(self, q, ids):
        ids = np.asarray(ids, dtype="i8")
        if (
            ids.ndim != 1
            or not len(ids)
            or ids.min() < 0
            or ids.max() >= len(self.paid)
            or not self.paid[ids].all()
        ):
            raise ValueError("An index miss requires a new build")
        slots = self.slot[ids]
        v = np.empty((len(ids), len(q[0])), "f")
        for key in np.unique(slots):
            active = slots == key
            v[active] = self.parts[key].payload.read(q, self.offset[ids[active]])
        return v


def signals(text, sparse, questions):
    d = sparse.signals(questions)
    d.update(bm=text.bm.score(questions))
    return d


def prepare(text, signals, questions, model):
    x, anchor = lexical(signals, text.sizes, questions)
    base = calc(model, x)
    return x, anchor, base


def demand(base, anchor, owned, lengths, strategy, width):
    offers = Offers(base, anchor)
    return offers.admit(slice(0, len(base)), owned, fees(lengths, "late"), strategy, width)


def light(data, bank, queries, model, width=None):
    """Either assess all materialized rows, or a fresh per-query short list."""
    x, ids, base = data
    forecasts = intercept(base)
    work = np.zeros(len(base), dtype="i8")
    ordered = np.flatnonzero(bank.paid)
    if width is not None:
        candidates = np.argsort(-base, axis=1, kind="stable")[:, :width]
    for i, q in enumerate(queries):
        available = ordered if width is None else np.union1d(candidates[i], ids[i])
        v = bank.read(q, available)
        g = v[np.searchsorted(available, ids[i])]
        stats = channel(g[None, :TOP], g[None, TOP:])
        block = expensive(v[None], stats, "late")[0]
        descriptor = combine(x[i, available], None, block, "late")
        forecasts[i, available] = intercept(calc(model, descriptor))
        work[i] = bank.tokens[available].sum()
    return forecasts, work


def guided(text, questions, signals, dense, bank, queries, model):
    if not bank.paid.all():
        raise ValueError("The unrestricted model needs all passage responses")
    available = np.arange(len(bank.paid))
    out = []
    for i, (prompt, q) in enumerate(zip(questions, queries, strict=True)):
        local = {k: a[i : i + 1] for k, a in signals.items()}
        local.update(dense=dense[i : i + 1, 0], raw=dense[i : i + 1, 1])
        x = design(text.sizes, prompt, local)
        anchor = guides(x[None, :, -4], text.sizes)[0]
        v = bank.read(q, available)
        g = v[anchor]
        stats = channel(g[None, :12], g[None, 12:])
        descriptor = describe(x, contrast(v[None], stats)[0])
        out.append(intercept(calc(model, descriptor)))
    return np.stack(out), np.full(len(out), bank.tokens.sum(), dtype="i8")


def display(text, forecast):
    """Return all three actual views and their addresses."""
    n, m = forecast.shape
    view = np.zeros((n, m), bool)
    rank, price = extension("acquire").order(forecast, forecast, text.costs, view)[:2]
    count = (text.sizes[price].cumsum(1) <= 1024).sum(1)
    results = []
    for ids, b, k in zip(rank, price, count, strict=True):
        # Each level is independently displayable. Charge the full output.
        levels = [orjson.Fragment(text.format(keys)) for keys in (ids[:8], ids, b[:k])]
        results.append(orjson.dumps(levels))
    return rank, price, count, results
