"""A cited passage is either empty, a set of exact sentence spans or the entire source."""

from dataclasses import dataclass

import numpy as np

from .finish_attention import content, probs, scoped, split
from .finish_field import Catalog, windows
from .finish_segments import Paragraph, show
from .turns import passage


@dataclass
class Page:
    keys: tuple
    docs: list
    levels: tuple
    score: list
    overlap: list
    dense: list

    def entire(self, level):
        keys = set(self.levels[level])
        return [
            np.full(len(v.words), k in keys, bool)
            for k, v in zip(self.keys, self.docs, strict=True)
        ]

    def menu(self, kind, whole, previous=None, budget=512):
        if previous is None:
            previous = [None] * len(self.keys)
        grid = []
        for doc, score, lex, dense, old in zip(
            self.docs, self.score, self.overlap, self.dense, previous, strict=True
        ):
            theta = probs(kind, doc.words, score, lex, dense)
            grid.append(windows(doc.words, theta, whole, old, budget))
        return Catalog(grid)

    def verify(self, flags, limit, prior=None):
        words = 0
        for k, (doc, w) in enumerate(zip(self.docs, flags, strict=True)):
            if np.shape(w) != (len(doc.words),) or np.asarray(w).dtype != bool:
                raise ValueError("Invalid excerpt mask")
            if prior is not None and not np.all(w[prior[k]]):
                raise ValueError("A previous release was removed")
            words += np.asarray(doc.words)[w].sum()
        if words > limit:
            raise ValueError("Source word limit exceeded")
        return int(words)

    def emit(self, flags):
        return "".join(
            passage(k, show(v, w))
            for k, v, w in zip(self.keys, self.docs, flags, strict=True)
            if w.any()
        )

    def plaintext(self, flags):
        return [
            doc.quote(a, b)
            for doc, w in zip(self.docs, flags, strict=True)
            for a, b in doc.intervals(w)
        ]

    def layout(self, flags):
        return np.concatenate(flags)

    def separate(self, x):
        ptr = np.cumsum([0, *[len(v.content) for v in self.docs]])
        if np.shape(x) != (ptr[-1],):
            raise ValueError("Missing or repeated sentence")
        return [x[i:j] for i, j in zip(ptr[:-1], ptr[1:], strict=True)]


class Witness:
    """Reference-dependent grading only. No target-dependent features for any reader."""

    def __init__(self, page, x, question, reference, targets):
        self.by_id = {k: i for i, k in enumerate(page.keys)}
        self.rows = []
        self.desired = content(reference) - content(question)
        self.available = set()
        self.costs = []
        self.markers = []
        self.terms = []
        self.targets = []
        self.sources = []
        for options in targets:
            if not len(options):
                raise ValueError("Empty alignment")
            indices = []
            for k in options:
                idx = self.by_id.get(k)
                doc = Paragraph.from_text(x[k]) if idx is None else page.docs[idx]
                values = [self.desired & content(s) for s in doc.content]
                self.available.update(set().union(*values))
                self.sources.append(idx)
                self.costs.append(np.array(doc.words))
                self.markers.append(np.array([len(scoped(split(t))) for t in doc.content]))
                self.terms.append(values)
                indices.append(len(self.sources) - 1)
            self.targets.append(indices)
        if not len(self.targets):
            raise ValueError("Missing evidence")
        self.memo = {}

    def evaluate(self, flags):
        k = np.packbits(np.concatenate(flags)).tobytes()
        if k not in self.memo:
            self.memo[k] = self._score(flags)
        return self.memo[k]

    def _score(self, flags):
        terms = set()
        touched = whole = portion = cut = missing = 0
        for options in self.targets:
            best = 0.0
            omitted = lost = 0
            for k in options:
                i = self.sources[k]
                if i is None or not flags[i].any():
                    continue
                take = flags[i]
                for pos in np.flatnonzero(take):
                    terms.update(self.terms[k][pos])
                fraction = self.costs[k][take].sum() / self.costs[k].sum()
                if fraction > best:
                    best = fraction
                    omitted = int(fraction < 1)
                    lost = int(self.markers[k][~take].sum())
            touched += int(best > 0)
            whole += int(best == 1)
            portion += best
            cut += omitted
            missing += lost
        n = len(self.targets)
        mean = portion / n
        recall = len(terms) / len(self.available) if self.available else mean
        objective = 0.4 * recall + 0.2 * (mean + touched / n + int(touched == n))
        return dict(
            touched=touched / n,
            any_all=int(touched == n),
            fraction=whole / n,
            complete=int(whole == n),
            portion=mean,
            known=int(bool(self.available)),
            terms=len(self.available),
            found=len(terms),
            credit=recall,
            cut=cut,
            dropped=missing,
            objective=objective,
        )


def sort_by_score(page, values, cap):
    """Fixed-budget alternative using published keep logits, keeping whole sentences."""
    a = np.concatenate([np.array(v.words) for v in page.docs])
    if a.shape != np.shape(values) or not np.isfinite(values).all() or cap < 0:
        raise ValueError("Missing sentence score")
    out = np.zeros(len(a), bool)
    for k in np.argsort(-values, kind="stable"):
        if a[k] <= cap:
            out[k] = True
            cap -= int(a[k])
    return page.separate(out)
