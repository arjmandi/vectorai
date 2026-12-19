"""Reference locations are consulted only for grading, never to score a passage."""

from dataclasses import dataclass

import numpy as np

from .reciprocal_view import COUNTS, WIDTHS
from .shelves_grade import resamples, titles
from .vertex_score import group, indices

CONTRASTS = (
    *(
        ("four", "rank", 32, k)
        for k in ("start", "filtered", "direct", "one", "separate", "flow", "contextual", "paid")
    ),
    *(("primary", "rank", 32, k) for k in ("direct", "paid")),
    *((q, "zoom", 4096, k) for q in ("primary", "four") for k in ("direct", "contextual", "paid")),
)
COLUMNS = ("complete", "fraction", "any", "words", "items", "outside", "new", "rescued")
LABELS = (*(("rank", n) for n in COUNTS), *(("zoom", n) for n in WIDTHS), ("single", 1024))


def answer(bits, need, show):
    seen = int(np.bitwise_or.reduce(bits[show], initial=0)).bit_count()
    if seen > need or need < 1:
        raise ArithmeticError("Inconsistent source counts")
    return float(seen == need), seen / need


@dataclass
class Labels:
    book: np.ndarray
    support: np.ndarray
    need: np.ndarray
    old: np.ndarray
    mapped: np.ndarray
    words: np.ndarray

    @classmethod
    def from_edition(cls, x, meta):
        n = len(x.qs)
        words = np.array([len(p.split()) for p in x.docs], "i")
        if not np.array_equal(words[x.ids], x.cost) or len(meta["target"]) != n:
            raise ValueError("Check preceding reader and edition")
        need = np.asarray(meta["hops"])
        if (
            not np.array_equal(need, list(map(len, meta["target"])))
            or not np.isin(need, range(1, 5)).all()
        ):
            raise ValueError("Invalid source counts")
        bits = np.zeros((n, len(words)), np.uint8)
        old = np.zeros_like(bits, bool)
        valid = np.ones(n, bool)
        for j, row in enumerate(meta["target"]):
            old[j, x.ids[j]] = True
            for k, s in enumerate(row):
                a = meta["aligned"][s]
                bits[j, a] |= 1 << k
                if not a:
                    valid[j] = False
        return cls(np.full(n, x.book), bits, need, old, valid, words)

    def verify_sets(self):
        found = np.bitwise_count(np.bitwise_or.reduce(self.support, axis=1))
        if not np.array_equal(found == self.need, self.mapped):
            raise ArithmeticError("Inconsistent alignment status")
        visible = self.support * self.old
        n = np.bitwise_count(np.bitwise_or.reduce(visible, axis=1))
        eligible = np.bitwise_count(np.bitwise_or.reduce(self.support[:, self.words >= 30], axis=1))
        return dict(
            book=self.book,
            mapped=self.mapped,
            four=self.need == 4,
            one=self.need == 1,
            omitted=n < self.need,
            feasible=eligible == self.need,
            needed=self.need,
            missing=self.need - n,
        )

    def grade(self, selected):
        if (
            selected.ndim != 2
            or selected.shape[0] != len(self.need)
            or np.any((selected < -1) | (selected >= len(self.words)))
        ):
            raise ValueError("Check returned addresses")
        used = selected >= 0
        ix = np.arange(len(self.book))[:, None]
        out = ~self.old[ix, selected] & used
        seen = self.support[ix, selected] * used
        n = np.bitwise_count(np.bitwise_or.reduce(seen, axis=1))
        incoming = np.bitwise_count(np.bitwise_or.reduce(seen * out, axis=1))
        present = np.bitwise_count(np.bitwise_or.reduce(seen * ~out, axis=1))
        full = n == self.need
        return np.column_stack(
            (
                full,
                n / self.need,
                n > 0,
                (self.words[selected] * used).sum(1),
                used.sum(1),
                out.sum(1),
                incoming,
                full & (present < self.need),
            )
        )


def populations(labels):
    t = labels["book"]
    valid = labels["mapped"]
    chosen = valid & (t != 37)
    four = labels["four"]
    missing = chosen & labels["omitted"]
    return dict(
        primary=chosen,
        four=chosen & four,
        one=chosen & labels["one"],
        omitted=missing,
        four_omitted=missing & four,
        corrected=valid,
        all=np.ones(len(t), bool),
        all_four=four,
    )


def summarize(labels, data, method, mode, size):
    book = labels["book"]
    for key, use in populations(labels).items():
        if not use.any():
            continue
        ix, sizes = indices(book, use)
        v = titles(data[ix], sizes)
        yield dict(
            subset=key,
            method=method,
            view=mode,
            budget=size,
            n=len(ix),
            works=len(v),
            hits=int(data[ix, 0].sum()),
            from_outside=int(data[ix, -1].sum()),
            **dict(zip(COLUMNS, v.mean(0), strict=True)),
        )


def details(labels, data, method, mode, size):
    work = group(labels["book"])
    for key, use in populations(labels).items():
        if key not in ("primary", "four"):
            continue
        for b in np.unique(work[use]):
            sel = use & (work == b)
            yield dict(
                subset=key,
                book=b,
                method=method,
                view=mode,
                budget=size,
                n=sel.sum(),
                hits=int(data[sel, 0].sum()),
                **dict(zip(COLUMNS, data[sel].mean(0), strict=True)),
            )


def compare(labels, scores, repeats=20000):
    result = []
    rng = np.random.default_rng(87241)
    if len(CONTRASTS) != 16:
        raise ArithmeticError("Wrong family")
    draws = {}
    for key, mode, count, other in CONTRASTS:
        use = populations(labels)[key]
        ix, sizes = indices(labels["book"], use)
        x = scores["gradient", mode, count][ix, 0]
        y = scores[other, mode, count][ix, 0]
        n = len(sizes)
        if n not in draws:
            draws[n] = resamples(rng, "title", sizes, repeats)
        delta = titles(x - y, sizes)
        samples = draws[n] @ delta
        cut = 0.025 / len(CONTRASTS)
        lo, hi, low, high = np.quantile(samples, (0.025, 0.975, cut, 1 - cut))
        result.append(
            dict(
                subset=key,
                view=mode,
                budget=count,
                control=other,
                n=len(ix),
                works=n,
                positive=(x > y).sum(),
                negative=(x < y).sum(),
                difference=delta.mean(),
                low95=lo,
                high95=hi,
                low=low,
                high=high,
                family=len(CONTRASTS),
                repeats=repeats,
            )
        )
    return result
