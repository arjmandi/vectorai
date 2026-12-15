"""Choose a succinct chapter address by average top-one accuracy on validation books."""

import json
import time
from itertools import product

import numpy as np

from src.data import OUT
from src.landmarks import LIMITS, Dictionary, assignment, evaluate, parameters

from .address_data import Estimate, source
from .common import write
from .story_data import ids, targets

CONFIG = OUT / "addresses.json"
RATES = [
    "bm",
    "inverse",
    "tfidf",
    "count",
    "learned",
    "signed",
    "difference",
    "weighted",
    "separation",
    "root",
    "blend",
]
POLICIES = ["own", "bm", "expected", "positive", "margin", "contrast"]


def recipe(s, r, q="binary", norm=False):
    return dict(score=s, admit=r, query=q, cosine=norm)


def grid():
    for s, r, q in product(RATES, POLICIES, ("binary", "log")):
        yield recipe(s, r, q)
    for s, r in product(
        ("bm", "inverse", "tfidf", "learned", "signed", "blend"), ("own", "bm", "margin")
    ):
        yield recipe(s, r, "cosine", True)
    for s in ("bm", "count", "tfidf", "blend"):
        yield recipe(s, "own", "term")


def ranking(y, correct):
    if y.ndim != 2 or len(y) != len(correct) or not np.isfinite(y).all():
        raise ValueError("Invalid relevance scores")
    actual = y[np.arange(len(y)), correct, None]
    ahead = (y > actual).sum(1)
    ties = (y == actual).sum(1)
    harmonic = np.r_[0.0, (1.0 / np.arange(1, y.shape[1] + 1)).cumsum()]
    rr = (harmonic[ahead + ties] - harmonic[ahead]) / ties
    return (ahead == 0) / ties, rr


class Questions:
    def __init__(self, split, bid, model, trim=0):
        self.texts = source(split, bid)
        self.n = len(self.texts)
        if self.n < 2:
            return
        self.d = d = Dictionary.build(self.texts)
        self.pred = model(d)
        # Queries become available only after document encoding.
        quotes = targets(split, bid)["chapters"]
        self.prompts = [s if not trim else " ".join(s.split()[:trim]) for v in quotes for s in v]
        counts = [len(x) for x in quotes]
        self.correct = np.repeat(np.arange(len(counts)), counts)
        self.weights = np.repeat(1.0 / np.asarray(counts), counts) / len(counts)
        self.q = d.queries(self.prompts)
        self.queries = {
            mode: parameters(d, self.q, mode) for mode in ("binary", "term", "log", "cosine")
        }

    def run(self, scheme, assigned=None):
        d = self.d
        coef, order = assignment(d, self.pred, scheme) if assigned is None else assigned
        q = self.queries[scheme["query"]]
        for cap in LIMITS:
            yield evaluate(d, q, coef, order, cap, scheme["cosine"])


def select():
    start = time.perf_counter()
    model = Estimate()
    cfg = list(grid())
    matrix = []
    for bid in ids("val"):
        z = Questions("val", bid, model)
        if z.n < 2:
            continue
        scores = []
        assigned = {}
        for rule in cfg:
            key = rule["score"], rule["admit"]
            if key not in assigned:
                assigned[key] = assignment(z.d, z.pred, rule)
            scores.append(
                [z.weights @ ranking(y, z.correct)[0] for y in z.run(rule, assigned[key])]
            )
        matrix.append(scores)
        print(bid, z.n, len(z.correct), round(time.perf_counter() - start, 2), flush=True)
    results = np.mean(matrix, axis=0)
    rows = []
    for i, rule in enumerate(cfg):
        a = results[i]
        rows.append(
            dict(
                rule=i,
                **rule,
                short=a[:4].mean(),
                mean=a[:-1].mean(),
                all=a[-1],
                **{"k" + str(k): v for k, v in zip(LIMITS[:-1], a[:-1], strict=True)},
            )
        )
    write("address_valid_sweep", rows)

    def chosen(field="mean", plain=False, certified=False):
        pool = [
            r
            for r in rows
            if (
                not plain
                or (
                    r["score"] in ("bm", "count", "inverse", "tfidf")
                    and r["admit"] in ("own", "bm")
                )
            )
            and (not certified or (r["score"] != "signed" and not r["cosine"]))
        ]
        winner = max(pool, key=lambda r: r[field])
        print(field, plain, certified, winner, flush=True)
        return cfg[winner["rule"]]

    result = dict(
        learned=chosen(),
        simple=chosen(plain=True),
        brief=chosen(field="short"),
        full=chosen(field="all"),
        certificate=chosen(certified=True),
    )
    CONFIG.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    select()
