"""A distinguishable generated headline and a nested record of source word addresses."""

from dataclasses import dataclass

import numpy as np
from rapidfuzz.distance import LCSseq

from .accounts import WORDS
from .draft import links, normalize
from .scope import Scope, cues


def clip(text, n):
    if n < 0:
        raise ValueError("Invalid budget")
    return " ".join(text.split()[:n])


@dataclass
class Evidence:
    words: list
    title: str
    scope: Scope
    alignment: np.ndarray

    @classmethod
    def from_text(cls, source, lengths, headline):
        words = source.split()
        title = clip(headline, 48)
        schema = Scope.from_cues(cues(words), np.asarray(lengths))
        p = links(normalize(source), WORDS.findall(title.lower())).scores[:, 1]
        return cls(words, title, schema, np.clip(p, 0, 1))

    def pick(self, site, pair, scale, condition=0, keep=True, required=()):
        """Select under the actual remaining display capacity."""
        budget = 144 - len(self.title.split()) * keep
        factor = 1 + condition * self.alignment
        if not np.isfinite(condition) or condition < -1:
            raise ValueError("Invalid title interaction")
        x = self.scope.select(site * factor, pair, budget, 6, 3, scale, 0.0, required=required)[0]
        if self.scope.omitted(x) or len(x) > budget or not set(required).issubset(x):
            raise ArithmeticError("Invalid expansion")
        return np.asarray(x, dtype=int)

    def excerpts(self, ids):
        ids = np.asarray(ids, dtype=int)
        if ids.ndim != 1 or (
            ids.size and (ids[0] < 0 or ids[-1] >= len(self.words) or not (np.diff(ids) > 0).all())
        ):
            raise ValueError("Invalid source addresses")
        if not ids.size:
            return []
        return [
            (int(a[0]), int(a[-1] + 1), " ".join(self.words[k] for k in a))
            for a in np.split(ids, np.flatnonzero(np.diff(ids) != 1) + 1)
        ]

    def render(self, ids, pinned):
        return " ".join(
            ([self.title] if pinned and self.title else []) + [s for _, _, s in self.excerpts(ids)]
        )

    def describe(self, a, b, u, g):
        t = WORDS.findall(self.title.lower())

        def info(ids):
            visible = self.render(ids, False)
            raw = WORDS.findall(visible.lower())
            match = LCSseq.similarity(t, raw)
            mask = np.zeros(len(u), bool)
            mask[ids] = True
            return [
                len(ids),
                len(self.excerpts(ids)),
                u[mask].sum(),
                g[mask[:-1] & mask[1:]].sum(),
                float(self.alignment[mask].sum()),
                len(set(raw) & set(t)),
                match,
                match / max(1, len(t)),
            ]

        p, q = info(a), info(b)
        return np.asarray(
            [
                len(self.title.split()),
                len(t),
                len(self.words),
                len(set(t)),
                self.alignment.sum(),
                self.alignment.max(initial=0),
                sum(x.isdigit() for x in t),
                sum(cues(self.title.split())),
                *p,
                *q,
                *[y - x for x, y in zip(p, q, strict=True)],
            ],
            dtype="d",
        )


def fold(scores, count):
    """Choose exactly count notices to move to history. Original order breaks ties."""
    scores = np.asarray(scores, dtype="d")
    if (
        scores.ndim != 1
        or not np.isfinite(scores).all()
        or not isinstance(count, (int, np.integer))
        or not 0 <= count <= len(scores)
    ):
        raise ValueError("Invalid exposure choices")
    mask = np.zeros(len(scores), bool)
    mask[np.argsort(-scores, kind="stable")[:count]] = True
    return mask


def learned(x, y, penalty=80):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if (
        x.ndim != 2
        or len(x) < 2
        or y.shape != (len(x),)
        or penalty <= 0
        or not np.isfinite(penalty)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Invalid development panel")
    scale = np.maximum(1e-8, x.std(0))
    z = (x - x.mean(0)) / scale
    w = np.linalg.solve(z.T @ z + penalty * np.eye(z.shape[1]), z.T @ (y - y.mean()))
    return dict(
        mean=x.mean(0).tolist(), scale=scale.tolist(), coef=w.tolist(), offset=float(y.mean())
    )


def forecast(x, w):
    return w["offset"] + (np.asarray(x) - w["mean"]) / w["scale"] @ w["coef"]
