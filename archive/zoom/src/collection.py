"""One index for many independent quotation requests. A read returns original source intervals."""

import json
import re
from dataclasses import dataclass

import numpy as np
from catboost import CatBoostClassifier

from .claims import distribution, features, multiplicity
from .coverage import choose, kernel
from .data import OUT
from .effort import assign
from .wordfield import Library, prepare

COUNTS = tuple(range(1, 17))


@dataclass(frozen=True)
class Evidence:
    book: str
    start: int
    stop: int
    text: str


@dataclass
class Proposal:
    centers: np.ndarray
    low: np.ndarray
    high: np.ndarray
    posterior: np.ndarray
    likelihood: np.ndarray
    work: np.ndarray


@dataclass
class Zoom:
    """A stable address stack. Prefixes always see the same exact quotations."""

    windows: list[Evidence]
    expected: np.ndarray

    def level(self, k):
        if not 1 <= k <= len(self.windows):
            raise ValueError("Invalid depth")
        return self.windows[:k]

    def at_price(self, price):
        if not 0 <= price <= 1:
            raise ValueError("Unknown budget")
        return self.level(1 + int(np.sum(np.diff(self.expected) > price)))


class Reader:
    def __init__(self):
        self.cover, self.offset, self.present = [
            CatBoostClassifier().load_model(str(OUT / f"claims-{m}.cbm"))
            for m in ("cover", "offset", "presence")
        ]
        self.cfg = json.loads((OUT / "claims.json").read_text())
        self.prices = json.loads((OUT / "claims-price.json").read_text())
        kernel()

    def estimate(self, library, attrs, q):
        if not q or not all(
            isinstance(a, str) and isinstance(b, str) and (a.strip() or b.strip()) for a, b in q
        ):
            raise ValueError("Give text before or after a missing quotation")
        x, f, work = library.table.describe([prepare(a, b) for a, b in q])
        edge = library.bounds
        tag = np.searchsorted(edge[1:], x, side="right")
        lo, hi = edge[tag], edge[tag + 1]
        multi = multiplicity(x, lo + 2, hi - 3)
        query = contexts(q)
        y = features(x, f, work, query, edge, attrs)
        counts = 1 if len(q) < 12 else 3

        def predict(net):
            return net.predict(
                y.reshape(-1, y.shape[2]), prediction_type="RawFormulaVal", thread_count=counts
            ).astype("f")

        z = predict(self.cover).reshape(x.shape)
        shape = predict(self.offset).reshape((*x.shape, 15))
        raw = distribution(z, shape, multi, normal="raw", **self.cfg)
        total = raw.sum((1, 2))
        posterior = raw / total[:, None, None]
        value = posterior.sum(2)
        score = f[:, :, 0]
        u = np.column_stack(
            [
                np.sort(z, axis=1)[:, -8:],
                np.sort(value, axis=1)[:, -8:],
                total,
                (posterior * posterior).sum((1, 2)),
                (posterior * np.log(posterior + 1.0e-14)).sum((1, 2)),
                score[:, [0, 1, 2, 3, 7, 15, 31, 63]],
                score.mean(1),
                score.std(1),
                query,
                work[:, :3],
            ]
        )
        prob = self.present.predict_proba(u, thread_count=counts)[:, 1]
        return Proposal(x, lo, hi, posterior, prob, work)


class Collection:
    def __init__(self, source, model=None, machine=None):
        if sum(max(0, len(v) - 4) for v in source.values()) < 64:
            raise ValueError("This reader requires 64 legal centers across the collection")
        self.lib = Library(source, machine)
        self.attrs = attributes(source)
        self.cost = self.attrs[:, 0].astype(int).clip(1)
        self.reader = model if model is not None else Reader()

    def decode(self, addresses):
        entries = []
        doc = np.searchsorted(self.lib.bounds[1:], addresses, side="right")
        for t, x in zip(doc, addresses, strict=True):
            book = self.lib.names[t]
            start = int(x - self.lib.bounds[t] - 2)
            stop = start + 5
            text = self.lib.texts[book]
            if not 0 <= start < stop <= len(text):
                raise ArithmeticError("Invalid interval")
            entries.append(Evidence(book, start, stop, " ".join(text[start:stop])))
        return entries

    def plan(self, questions, greedy=True):
        a = self.reader.estimate(self.lib, self.attrs, questions)
        ids, y, _ = choose(
            a.centers, a.high, a.posterior, COUNTS, "greedy" if greedy else "bounded", start=a.low
        )
        return a, ids, y * a.likelihood[:, None]

    def zoom(self, before, after):
        _, loc, y = self.plan([(before, after)])
        return Zoom(self.decode(loc[0, -1]), y[0])

    def search(self, questions, depth=8, mode="nested"):
        if depth not in COUNTS:
            raise ValueError("Choose 1 to 16 windows")
        if mode in {"fixed", "greedy"}:
            a = self.reader.estimate(self.lib, self.attrs, questions)
            ids, y, _ = choose(
                a.centers,
                a.high,
                a.posterior,
                (depth,),
                "bounded" if mode == "fixed" else "greedy",
                start=a.low,
            )
            return [self.decode(x[0]) for x in ids], a.work
        if mode not in {"batch", "nested", "price"}:
            raise ValueError("Invalid search mode")
        a, ids, y = self.plan(questions, mode != "batch")
        if mode == "price":
            if str(depth) not in self.reader.prices:
                raise ValueError("No price calibrated for that depth")
            count = 1 + (np.diff(y, axis=1) > self.reader.prices[str(depth)]).sum(1)
        else:
            count = assign(y, len(questions) * depth)
        return [self.decode(row[k - 1, :k]) for row, k in zip(ids, count, strict=True)], a.work


def attributes(source):
    names = re.compile(r"\b[A-Z][a-z]+")
    row = []
    for book in source.values():
        for s in book:
            a = s.strip()
            row.append(
                [
                    len(s.split()),
                    len(names.findall(s)),
                    int(bool(a) and a[0] in "“‘\"'"),
                    int(bool(a) and a[-1] in "”’\"'"),
                    int(bool("?" in a or "!" in a)),
                    a.count(","),
                ]
            )
    return np.array(row, "f")


def contexts(q):
    data = []
    for pair in q:
        side = []
        for s in pair:
            side.extend(
                [
                    len(s.split()),
                    s.count("“") + s.count('"'),
                    s.count("("),
                    s.count(":"),
                    sum(t.istitle() for t in s.split()),
                ]
            )
        data.append(side)
    return np.array(data, "f")
