"""Split the pre-review record, potential responses and reference data."""

import numpy as np

from src.withhold import Signal
from src.word_review import Screen

from .bid_fit import SLOTS, features
from .fragment_design import cache
from .fragment_fit import prediction, rows
from .hop_eval import Evidence, records
from .volume_data import BASE, full
from .word_limits import full_labels


class Review:
    def __init__(self, j, net):
        self.net = net
        name = net.name
        with np.load(cache(j)) as f:
            self.ids = f["ids"]
        with np.load(BASE / f"ettin400-{j}.npz") as f:
            assert np.array_equal(f["ids"], self.ids[:, :SLOTS])
            self.reply = f["scores"]
            self.fee = f["tokens"].astype("i")
        length = np.array([len(d.split()) for d in full(j)["docs"]], "i")
        self.words = length[self.ids]
        design = rows(j, name)
        raw = np.load(prediction(name, j)).astype("d")
        np.testing.assert_allclose(net.prior(design), raw, atol=1.0e-6, rtol=0.0)
        self.x = features(raw, design)
        self.raw = raw
        self.prior = net.adjust(raw)
        self.sensors = {}

    def signal(self, kind):
        if kind not in self.sensors:
            self.sensors[kind] = Signal(*self.net.channels(self.x, kind))
        return self.sensors[kind]

    def planner(self, channel):
        return Screen(self.prior, self.words, self.fee, self.signal(channel) if channel else None)

    def revise(self, mask, channel, style):
        if not mask.any():
            return self.prior
        # Offline replay receives a fresh copy with every unpurchased reply redacted.
        replies = np.full(self.reply.shape, np.nan, "f")
        replies[mask] = self.reply[mask]
        if style == "bayes":
            bins = np.full(mask.shape, -1, int)
            bins[mask] = self.net.bins(replies[mask])
            return self.signal(channel).revise(self.prior, bins, mask)
        changed = self.prior.copy()
        changed[np.nonzero(mask)] = self.net.update(self.x, replies, mask, style)
        return changed


class Audit:
    def __init__(self, j, review):
        x, y = records(j, "volume")
        self.meta = m = Evidence(x, y)
        self.hit = full_labels(x, y)["hits"][np.arange(m.n)[:, None], review.ids]
        self.j = j
        self.words = review.words
        self.fee = review.fee
        self.groups = m.subsets("volume") if j != 37 else {}
        self.groups["denominator"] = np.ones(m.n, bool)
        self.groups["corrected"] = m.aligned

    def score(self, mask, show, fields, grid=False):
        w = (self.words * show).sum(1)
        if max(w) > 1024:
            raise ValueError("Display overflow")
        n = np.bitwise_count(np.bitwise_or.reduce(self.hit * show, axis=1))
        full = n == self.meta.needed
        frac = n / self.meta.needed
        tokens = (self.fee * mask).sum()
        out = []
        for label in (
            ("primary",) if grid else ("primary", "hop4", "distant", "denominator", "corrected")
        ):
            if label not in self.groups:
                continue
            use = self.groups[label]
            if not np.any(use):
                continue
            eligible = self.meta.aligned[use] * ((self.j != 37) or label == "corrected")
            complete = (full[use] * eligible).mean()
            fraction = (frac[use] * eligible).mean()
            selected = mask[use]
            out.append(
                dict(
                    **fields,
                    book=self.j,
                    n=int(use.sum()),
                    subset=label,
                    questions=len(mask),
                    complete=complete,
                    fraction=fraction,
                    reward=complete + 0.5 * fraction,
                    words=w[use].mean(),
                    shown=show[use].sum(1).mean(),
                    empty=(w[use] == 0).mean(),
                    tokens=int(tokens),
                    full_cost=int(self.fee.sum()),
                    reads=int(mask.sum()),
                    skipped=int((mask.sum(1) == 0).sum()),
                    local_reads=selected.sum(1).mean(),
                    local_tokens=(self.fee[use] * selected).sum(1).mean(),
                )
            )
        return out
