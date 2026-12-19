"""Scoring rules for complete, partially available and repeatedly printed sources."""

from dataclasses import dataclass

import numpy as np

from .rooted_features import patterns
from .rooted_law import ALPHA, CUTS
from .shelves_grade import resamples, titles
from .vertex_score import group, indices

COMP = (("blind", "pairs"), ("blind", "start"), ("feedback", "blind"))
ADDITIONAL = (
    ("blind", "fraction"),
    ("blind", "mean"),
    ("blind", "mode"),
    ("blind", "original"),
    ("pairs", "local"),
    ("feedback", "pairs"),
)
FIELDS = ("complete", "fraction", "any", "words", "utility")


@dataclass
class Panel:
    book: np.ndarray
    support: np.ndarray
    need: np.ndarray
    valid: np.ndarray
    words: np.ndarray

    def labels(self):
        four = self.need == 4
        single = self.valid & (self.book != 37)
        return dict(
            all=np.ones(len(self.need), bool),
            four=four,
            unique=self.valid,
            single=single,
            four_single=single & four,
            one=self.need == 1,
        )

    def state(self):
        return patterns(self.support[:, :3] != 0)

    def metrics(self, order, depths=CUTS):
        if (
            order.ndim != 2
            or len(order) != len(self.book)
            or order.dtype.kind not in "ui"
            or np.any(order < 0)
            or np.any(order >= self.support.shape[1])
            or np.max(depths) > order.shape[1]
            or np.min(depths) < 1
            or np.any(np.diff(np.sort(order, axis=1), axis=1) == 0)
        ):
            raise ValueError("Check proposed display")
        cols = np.asarray(depths) - 1
        flags = np.take_along_axis(self.support, order, axis=1)
        got = np.bitwise_count(np.bitwise_or.accumulate(flags, axis=1)[:, cols]).astype(int)
        displayed = np.cumsum(np.take_along_axis(self.words, order, axis=1), axis=1)[:, cols]
        if (
            np.any(got > self.need[:, None])
            or np.any(np.diff(got, axis=1) < 0)
            or np.any(np.diff(displayed, axis=1) <= 0)
        ):
            raise ArithmeticError("Inconsistent display expansion")
        part = got / self.need[:, None]
        full = got == self.need[:, None]
        return dict(
            complete=full, fraction=part, any=got > 0, words=displayed, utility=full + ALPHA * part
        )


def annotations(meta, ids, cost, book):
    if len(meta["target"]) != len(ids) or ids.shape != cost.shape or np.min(cost) < 1:
        raise ValueError("Check annotations")
    support = np.zeros(ids.shape, "u1")
    need = np.array([len(row) for row in meta["target"]], "i")
    valid = np.zeros(len(ids), bool)
    if np.min(need) < 1 or np.max(need) > 4 or not np.array_equal(need, meta["hops"]):
        raise ValueError("Check true source counts")
    for j, row in enumerate(meta["target"]):
        selected = [meta["aligned"][v] for v in row]
        valid[j] = all(len(x) == 1 for x in selected) and len({x[0] for x in selected}) == len(row)
        for i, options in enumerate(selected):
            support[j, np.isin(ids[j], options)] |= 1 << i
    return Panel(np.full(len(ids), book), support, need, valid, cost)


def grades(panel, t, auto):
    changes = panel.state()
    known = t["given"][np.arange(len(changes)), changes]
    plans = {k: t[k] for k in auto}
    plans["feedback"] = known
    values = {k: panel.metrics(a) for k, a in plans.items()}
    for key in values:
        if key != "original":
            for metric in FIELDS:
                if not np.array_equal(values[key][metric][:, 0], values["start"][metric][:, 0]):
                    raise ArithmeticError("Changed initial view")
    for k in values:
        values[k]["changed"] = np.column_stack(
            [
                np.any(
                    np.sort(plans[k][:, :d], axis=1) != np.sort(plans["start"][:, :d], axis=1),
                    axis=1,
                )
                for d in CUTS
            ]
        )
    return values


def means(book, use, stats):
    idx, sizes = indices(book, use)
    keys = tuple(stats)
    z = np.column_stack([stats[k][idx] for k in keys])
    if not np.isfinite(z).all() or z.shape[1] != len(keys):
        raise ValueError("Nonfinite or nonscalar measure")
    sums = titles(z, sizes)
    return dict(n=len(idx), works=len(sizes), **dict(zip(keys, sums.mean(0), strict=True)))


def ratios(panel, values):
    totals = []
    details = []
    for name, use in panel.labels().items():
        if not np.any(use):
            continue
        for method, data in values.items():
            for j, d in enumerate(CUTS):
                stats = {k: v[:, j] for k, v in data.items()}
                a = stats["complete"]
                b = values["start"]["complete"][:, j]
                totals.append(
                    dict(
                        subset=name,
                        method=method,
                        depth=d,
                        count=a[use].sum(),
                        gains=(a & ~b & use).sum(),
                        losses=(~a & b & use).sum(),
                        **means(panel.book, use, stats),
                    )
                )
            if name in ("four", "all"):
                for work in np.unique(group(panel.book)[use]):
                    sl = use & (group(panel.book) == work)
                    details.append(
                        dict(
                            subset=name,
                            work=work,
                            method=method,
                            n=sl.sum(),
                            count=data["complete"][sl, -1].sum(),
                            **{k: v[sl, -1].mean() for k, v in data.items()},
                        )
                    )
    return totals, details


def compare(book, use, data, contrasts, planned, seed=71329, draws=20000):
    """Data columns can be correlated within a work and between readers."""
    idx, sizes = indices(book, use)
    delta = np.column_stack([data[a][idx].astype(float) - data[b][idx] for a, b in contrasts])
    v = titles(delta, sizes)
    freq = resamples(np.random.default_rng(seed), "title", sizes, draws)
    samples = freq @ v
    limits = np.quantile(samples, [0.025, 0.975, 0.025 / len(COMP), 1 - 0.025 / len(COMP)], axis=0)
    result = []
    for j, (a, b) in enumerate(contrasts):
        low, high, lo, hi = limits[:, j]
        primary = planned and (a, b) in COMP
        result.append(
            dict(
                left=a,
                right=b,
                n=len(idx),
                works=len(sizes),
                primary=int(primary),
                diff=v[:, j].mean(),
                low=low,
                high=high,
                adjusted_low=lo if primary else "",
                adjusted_high=hi if primary else "",
                positive=(delta[:, j] > 0).sum(),
                negative=(delta[:, j] < 0).sum(),
            )
        )
    return result


def paired(panel, data):
    tables = []
    for name in ("four", "all", "four_single", "single"):
        use = panel.labels()[name]
        for field in ("complete", "fraction", "utility"):
            values = {k: v[field][:, -1] for k, v in data.items()}
            rows = compare(
                panel.book, use, values, COMP + ADDITIONAL, name == "four" and field == "complete"
            )
            tables.extend(dict(subset=name, depth=32, metric=field, **r) for r in rows)
    return tables
