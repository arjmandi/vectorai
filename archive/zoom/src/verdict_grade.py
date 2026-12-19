"""Grade an already chosen quotation. Labels have no role in the reader."""

from dataclasses import dataclass

import numpy as np

from .beacon import outcomes, require, strength, validate_paid
from .beacon_field import POWERS, SIZE
from .beacon_stats import METRICS, QUALITY
from .menu_bound import SCALE, amount
from .trail import history


@dataclass(frozen=True)
class Answers:
    article: np.ndarray
    flags: np.ndarray
    quality: np.ndarray
    truth: np.ndarray
    same: np.ndarray
    winner: np.ndarray
    fees: np.ndarray

    @property
    def n(self):
        return len(self.winner)

    @classmethod
    def make(cls, y, raw, scores, source, article):
        validate_paid(y, raw)
        reference = outcomes(y, raw, scores, source, article)
        n = len(raw)
        win = strength(y, raw).argmax(1)
        same = np.arange(8) == win[:, None]
        coords = np.stack((y["starts"], y["ends"]), axis=-1)
        matching = np.stack((same & (coords == raw[:, :, :2]).all(2), same), axis=2)
        return cls(
            article,
            reference.flags(),
            scores.astype(float).reshape(n, 16),
            np.repeat(source.astype(bool), 2, axis=1),
            matching.reshape(n, 16),
            win,
            raw[:, :, 6],
        )

    def score(self, mask, code):
        require(
            code.shape == mask.shape
            and mask.ndim in (1, 2)
            and mask.shape[-1] == self.n
            and mask.dtype == np.uint8
            and code.dtype.kind in "iu"
            and code.min() >= 0
            and code.max() < 16,
            "Missing targets or decisions",
        )
        i = np.arange(self.n)
        require(
            np.all((code % 2 == 0) | ((mask & POWERS[code // 2]) > 0)), "Paid answer unavailable"
        )
        f = self.quality[i, code]
        hit = self.truth[i, code]
        full = self.winner * 2 + 1
        tokens = sum(self.fees[:, j] * ((mask & POWERS[j]) > 0) for j in range(8))
        return dict(
            reads=SIZE[mask],
            tokens=tokens,
            equal=self.same[i, code],
            contains=(mask & POWERS[self.winner]) > 0,
            f1=f,
            source=hit,
            f1_delta=f - self.quality[i, full],
            source_delta=hit.astype(float) - self.truth[i, full],
        )

    def table(self, mask, code):
        values = self.score(mask, code)
        z = {k: v.mean(1) for k, v in values.items()}
        for name, j in [("late", 2), ("hard", 3)]:
            for tail in ("", "_delta"):
                z[name + tail] = values["f1" + tail][:, self.flags[:, j]].mean(1)
        z["worst"] = np.minimum.reduce([z[k] for k in QUALITY])
        return z

    def columns(self, g):
        """Exact floating-point grades as signed integers. Only for a fixed number of checks."""
        require(np.unique(g["reads"]).size == 1, "Not a constant number of checks")
        v = [
            amount(float(a)) - amount(float(b))
            for a, b in zip(
                self.quality[np.arange(self.n), 2 * self.winner + 1], g["f1"], strict=True
            )
        ]
        return [
            int(g["reads"][0]) * self.n * SCALE,
            sum(v),
            -int(g["source_delta"].sum()) * SCALE,
            *(sum(t for t, keep in zip(v, self.flags[:, j], strict=True) if keep) for j in (2, 3)),
        ]

    def by_article(self, values):
        """Same sufficient statistics as beacon_stats.totals with one pass per metric."""
        groups, ids = np.unique(self.article, return_inverse=True)
        use = self.flags.astype(float)
        data = dict(
            n=np.bincount(ids),
            n_late=np.bincount(ids, use[:, 2]),
            n_hard=np.bincount(ids, use[:, 3]),
        )
        for metric in METRICS:
            base = metric.split("_")[0]
            key = metric
            if base in ("late", "hard"):
                key = "f1_delta" if metric.endswith("_delta") else "f1"
            j = 2 if base == "late" else 3 if base == "hard" else 0
            data[metric] = np.bincount(ids, values[key] * use[:, j])
        return [
            dict(
                article=i,
                **{k: int(v[i]) if k.startswith("n") else float(v[i]) for k, v in data.items()},
            )
            for i in range(len(groups))
        ]


def replay(journey, count, column):
    """Truncate a completed ordered path at independent or history-dependent counts."""
    require(
        np.all(journey.action.mask == 255)
        and count.ndim == 2
        and count.min() >= 0
        and count.max() <= 8
        and count.dtype.kind in "iu"
        and column in (0, 1, 2),
        "Bad path",
    )
    seq = history(journey.action.trace)
    prefix = np.column_stack(
        (
            np.zeros(len(seq), np.uint8),
            np.bitwise_or.accumulate(POWERS[seq], axis=1).astype(np.uint8),
        )
    )
    i = np.arange(len(seq))
    return prefix[i, count], journey.answer[i, count, column]
