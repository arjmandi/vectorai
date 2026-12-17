"""Select a request stop on validation only. Test fixed mixtures with hindsight."""

from dataclasses import dataclass

import numpy as np

from .glimpse_model import PENALTIES, name
from .glimpse_read import CAPS, DIRECT, FAMILIES, SELECTORS
from .portrait import ensure

STEPS = len(CAPS)
LAST = STEPS - 1
GAPS = tuple(i * 0.25 for i in range(49)) + (-1.0,)
KEYS = ("winner", "top", "rr", "hit", "gap", "words", "terminal", "postings", "distinct")
TYPES = {k: float if k in ("top", "rr", "gap") else int for k in KEYS}


@dataclass
class Panel:
    items: list
    by: dict
    weights: np.ndarray
    labels: np.ndarray
    resample: np.ndarray

    @property
    def books(self):
        return self.weights.shape[0]

    @property
    def q(self):
        return len(self.items)

    @classmethod
    def load(cls, stream):
        by = {}
        for d in stream:
            tag = d["method"]
            key = d["book"], int(d["chapter"]), int(d["reference"])
            level = CAPS.index(int(d["cap"]))
            block = by.setdefault(tag, {})
            if key not in block:
                block[key] = [None] * STEPS
            ensure(block[key][level] is None)
            v = tuple(TYPES[f](d[f]) for f in KEYS)
            n, b, t = map(int, (d["n"], d["ahead"], d["ties"]))
            ensure(n >= 2 and b >= 0 and 1 <= t <= n - b and key[1] <= n and 1 <= v[0] <= n)
            ensure(abs(v[1] - (b == 0) / t) < 1e-12 and v[3] == (v[0] == key[1]) and v[4] >= 0.0)
            ensure(abs(v[2] - sum(1.0 / i for i in range(b + 1, b + t + 1)) / t) < 1e-10)
            block[key][level] = v
        keys = list(by[DIRECT[0]])
        ensure(len(keys) > 0)
        data = {}
        for tag, table in by.items():
            ensure(list(table) == keys)
            x = np.array([table[key] for key in keys], float)
            ensure(x.shape == (len(keys), STEPS, len(KEYS)) and np.isfinite(x).all())
            data[tag] = {v: x[:, :, j].astype(TYPES[v]) for j, v in enumerate(KEYS)}
        lengths = data[DIRECT[0]]["words"]
        ensure(
            (lengths > 0).all()
            and (lengths[:, :-1] == np.minimum(lengths[:, -1:], np.array(CAPS[:-1]))).all()
        )
        for d in data.values():
            ensure(
                np.array_equal(lengths, d["words"])
                and np.array_equal(d["terminal"], lengths == lengths[:, -1:])
            )
        w, y = importance(keys)
        rng = np.random.default_rng(20179)
        resample = rng.integers(len(w), size=(10000, len(w)))
        return cls(keys, data, w, y, resample)

    def locate(self, tag, first, gap):
        d = self.by[tag]
        stop = (d["gap"] >= gap) & (gap >= 0.0) & (np.arange(STEPS) >= first)
        return (stop | (d["terminal"] == 1)).argmax(1)

    def assess(self, tag, level):
        d = self.by[tag]
        sel = np.arange(self.q), level
        a = {f: x[sel] for f, x in d.items()}
        tops = self.weights @ a["top"]
        base = d["top"][:, -1]
        summary = dict(
            queries=self.q,
            words=int(a["words"].sum()),
            fraction=a["words"].sum() / d["words"][:, -1].sum(),
            postings=int(a["postings"].sum()),
            distinct=int(a["distinct"].sum()),
            top=tops.mean(),
            rr=(self.weights @ a["rr"]).mean(),
            correct=int(a["hit"].sum()),
            first_index=(self.weights @ a["hit"]).mean(),
            short=int((a["terminal"] == 0).sum()),
            early_loss=int((base > a["top"]).sum()),
            early_win=int((base < a["top"]).sum()),
            disagree=int((a["winner"] != d["winner"][:, -1]).sum()),
        )
        return summary, tops


def importance(keys):
    books = list(dict.fromkeys(k[0] for k in keys))
    y = np.array([c for b, c, r in keys], int)
    w = np.zeros((len(books), len(keys)))
    book = np.array([b for b, c, r in keys])
    for i, bid in enumerate(books):
        mask = book == bid
        chapters = y[mask]
        counts = np.bincount(chapters)[1:]
        ensure((counts > 0).all() and len(counts) > 1)
        w[i, mask] = 1.0 / len(counts) / counts[chapters - 1]
    ensure(np.max(abs(w.sum(1) - 1.0)) < 1e-11)
    return w, y


def freeze(p):
    def score(tag):
        v = (p.weights @ p.by[tag]["top"]).mean(0)
        return v[0] + v[-1], sum(v[1:-1]), int(tag[-1])

    return {f: max([name(f, j) for j in range(len(PENALTIES))], key=score) for f in FAMILIES}


def grid(p, tag):
    for first in (0, 1, 2):
        for gap in GAPS:
            idx = p.locate(tag, first, gap)
            score, _ = p.assess(tag, idx)
            yield dict(first=first, gap=gap, **score)


def best_rule(rules, target):
    eligible = [r for r in rules if r["top"] >= target - 0.0025]
    if eligible:
        return min(eligible, key=lambda v: (v["words"], -v["top"], -v["rr"]))
    return min(rules, key=lambda v: (-v["top"], v["words"], -v["rr"]))


def interval(p, left, right):
    x = left - right
    low, high = np.quantile(x[p.resample].mean(1), [0.025, 0.975])
    return dict(
        delta=x.mean(), low=low, high=high, win=int((x > 1e-12).sum()), loss=int((x < -1e-12).sum())
    )


def envelope(rows, price):
    """Enumerate the two-point upper hull. Costs are totals across the same requests."""
    best = None
    for a in rows:
        if a["words"] > price:
            continue
        for b in rows:
            if b is a:
                frac = 0.0
            elif b["words"] <= price:
                continue
            else:
                frac = (price - a["words"]) / (b["words"] - a["words"])
            value = (1.0 - frac) * a["top"] + frac * b["top"]
            if best is None or value > best["score"]:
                best = dict(
                    shorter=a["method"],
                    cap=a["cap"],
                    longer=b["method"],
                    other_cap=b["cap"],
                    mix=frac,
                    score=value,
                    charge=(1.0 - frac) * a["words"] + frac * b["words"],
                )
    ensure(best is not None)
    return best


def analyze(p, split, fixed=None):
    ensure((split == "val") == (fixed is None))
    selected = freeze(p) if fixed is None else fixed["models"]
    order = selected["order"]
    tags = {**{k: k for k in DIRECT}, **selected, "reverse": "reverse" + order[-1]}
    rows = []
    contrasts = []
    screen = []
    adaptive = []
    pair = []
    books = []
    acc = {}
    trials = []
    for tag in p.by:
        for i, k in enumerate(CAPS):
            row, b = p.assess(tag, i)
            trials.append(dict(split=split, tag=tag, cap=k, **row))
    for f, tag in tags.items():
        for i, k in enumerate(CAPS):
            row, b = p.assess(tag, i)
            acc[f, k] = b
            rows.append(dict(split=split, method=f, tag=tag, cap=k, **row))
        acc[f, -1] = (acc[f, 0] + acc[f, 24]) / 2.0
    for k in (*CAPS, -1):
        for f in tags:
            if f == "order":
                continue
            rule = interval(p, acc["order", k], acc[f, k])
            contrasts.append(
                dict(
                    split=split,
                    cap=k,
                    other=f,
                    primary=int(k == -1 and f in ("counts", "positions", "history")),
                    positive=int(rule["low"] > 0),
                    **rule,
                )
            )
    full = [r for r in rows if r["cap"] == 0 and r["method"] in SELECTORS]
    name = (
        max(full, key=lambda r: (r["top"], r["rr"]))["method"] if fixed is None else fixed["full"]
    )
    target = next(r for r in full if r["method"] == name)
    choices = dict(full=name, models=selected, stops={})
    bid = list(dict.fromkeys(k[0] for k in p.items))
    policies = {}
    for f in SELECTORS:
        tag = tags[f]
        if fixed is None:
            rules = list(grid(p, tag))
            rule = best_rule(rules, target["top"])
            screen.extend(dict(split=split, method=f, chosen=int(r is rule), **r) for r in rules)
        else:
            rule = fixed["stops"][f]
        a = choices["stops"][f] = {k: rule[k] for k in ("first", "gap")}
        idx = p.locate(tag, **a)
        info, outcome = p.assess(tag, idx)
        policies[f] = outcome
        usage = {f"end{k}": int((idx == i).sum()) for i, k in enumerate(CAPS)}
        adaptive.append(dict(split=split, method=f, tag=tag, **a, **info, **usage))
        for kind, g in (("chosen", name), ("self", f)):
            effect = interval(p, outcome, acc[g, 0])
            ok = effect["low"] >= -0.01 and effect["delta"] >= -0.005
            pair.append(
                dict(
                    split=split,
                    method=f,
                    comparator=kind,
                    other=g,
                    **effect,
                    quality=int(ok),
                    passes=int(ok and info["fraction"] <= 0.5),
                )
            )
        for j, key in enumerate(bid):
            books.append(
                dict(
                    split=split,
                    book=key,
                    method=f,
                    short=acc[f, 24][j],
                    full=acc[f, 0][j],
                    adaptive=outcome[j],
                )
            )
    prices = []
    for r in adaptive:
        for kind in ("all", "own"):
            candidates = [
                v
                for v in rows
                if v["method"] in SELECTORS and (kind == "all" or v["method"] == r["method"])
            ]
            mix = envelope(candidates, r["words"])
            prices.append(
                dict(
                    split=split,
                    method=r["method"],
                    against=kind,
                    words=r["words"],
                    top=r["top"],
                    **mix,
                    gain=r["top"] - mix["score"],
                )
            )
    paired = [
        dict(split=split, other=f, **interval(p, policies["order"], policies[f]))
        for f in SELECTORS
        if f != "order"
    ]
    tables = dict(
        trials=trials,
        fixed=rows,
        contrasts=contrasts,
        adaptive=adaptive,
        conditions=pair,
        prices=prices,
        paired=paired,
        books=books,
    )
    if screen:
        tables["grid"] = screen
    if fixed is not None:
        ensure(fixed == choices)
    return choices, tables
