"""Calibrate observed quotations, then price another view. No new grades here."""

import csv
import sys
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from catboost import CatBoostRegressor

from src.absence import HOME, signature
from src.absence_cap import BUDGETS, Allocation
from src.absence_policy import Gate, project
from src.data import RESULTS
from src.recall import METHODS, Trace, propose, tables, utility

from .absence_cap import evaluate, ordering
from .absence_gate import Panel, learn
from .absence_offer import load
from .common import write


@dataclass
class Session:
    panel: Panel
    newest: list
    history: list
    regular: np.ndarray
    single: np.ndarray

    @classmethod
    def open(cls, fold, split):
        panel = Panel.read(fold, split, "flow")
        queries = [r.request() for r in panel.examples]
        offered = [panel.early, panel.mid, load(fold, split, "many")]
        d = panel.chosen
        recent, whole, usual, single = [], [], [], []
        for j, (name, stage) in enumerate(zip(METHODS, offered, strict=True)):
            last = Trace.from_offers(d[name], stage, queries, panel.length)
            recent.append(last)
            whole.append(last if j == 0 else whole[-1].push(last, offered[j - 1], stage))
            p = np.array([a.score() for a in stage])
            single.append((2 * j + 1) * (p > d[name + "_single"].cut))
            usual.append((2 * j + 2) * (p > d[name].cut))
        return cls(panel, recent, whole, np.column_stack(usual), np.column_stack(single))

    def outcomes(self):
        return tables([x.answers for x in self.panel.examples], self.history[2])


def path(fold, name):
    return HOME / f"recall-{fold}-{name}.cbm"


def fitted(fold, name, x=None, y=None):
    if x is not None:
        learn(x, y).save_model(str(path(fold, name)))
    return CatBoostRegressor().load_model(str(path(fold, name)))


def prices(fold, data, choice, rho, cut, train):
    first, middle, _ = train.history
    score = [utility(data, d, rho) for d in choice.T]
    (early, miss), (mid, mid_miss), (last, _) = score
    # Fit the incremental benefit of the final read after observing the middle one.
    final = np.column_stack([last - mid, mid_miss])
    values = np.full(len(data), np.nan)
    for k in range(4):
        holdout = cut == k
        model = learn(middle.x[~holdout], final[~holdout])
        values[holdout] = Gate.prediction(model, middle.x[holdout])[:, 0]
    dist = project(values.clip(-2.0, 2.0))
    left = np.column_stack([mid - early, last - early, miss, dist])
    fitted(fold, "first", first.x, left)
    fitted(fold, "second", middle.x, final)


def rho_for(fold):
    with (RESULTS / f"absence_{fold}_decision.csv").open() as f:
        return next(float(row["tuned_f1"]) for row in csv.DictReader(f) if row["method"] == "many")


def fit(fold):
    start = perf_counter()
    train, dev = Session.open(fold, "check"), Session.open(fold, "dev")
    data = train.outcomes()
    validation = dev.outcomes()
    rho = rho_for(fold)
    cut = np.array([int(signature(t.title), 16) % 4 for t in train.panel.examples])
    choice = []
    rows = []
    for j in range(3):
        for style in ["history", "newest"]:
            a = getattr(train, style)[j]
            b = getattr(dev, style)[j]
            offset = 2 * j if style == "newest" else 0
            y = data[:, 1 + offset : 2 * j + 3, 0].astype(float)
            assert y.shape == a.has.shape
            name = style + str(j)
            if style == "history":
                ranks = np.full(y.shape, np.nan)
                for k in range(4):
                    holdout = cut == k
                    model = learn(a.x[~holdout], y[~holdout])
                    ranks[holdout] = Gate.prediction(model, a.x[holdout])
                choice.append(propose(ranks, a.has).apply(rho / 2))
            model = fitted(fold, name, a.x, y)
            offer = propose(Gate.prediction(model, b.x), b.has, offset)
            cutoff, f1 = offer.fit(validation)
            rows.append(
                dict(
                    fold=fold,
                    style=style,
                    depth=j + 1,
                    inputs=a.x.shape[1],
                    rho=rho,
                    cutoff=cutoff,
                    dev_f1=f1,
                    bytes=path(fold, name).stat().st_size,
                )
            )
    prices(fold, data, np.column_stack(choice), rho, cut, train)
    result = dict(
        fold=fold,
        train=len(data),
        dev=len(validation),
        rho=rho,
        seconds=perf_counter() - start,
        answer_bytes=sum(r["bytes"] for r in rows),
        price_bytes=sum(path(fold, k).stat().st_size for k in ("first", "second")),
    )
    write(f"recall_{fold}_cut", rows)
    write(f"recall_{fold}_fit", [result])
    print("fit", result, flush=True)


def cutoffs(fold):
    with (RESULTS / f"recall_{fold}_cut.csv").open() as f:
        return {(r["style"], int(r["depth"]) - 1): float(r["cutoff"]) for r in csv.DictReader(f)}


def pricing(fold, journey):
    return tuple(
        Gate.prediction(fitted(fold, name), journey.history[k].x)
        for k, name in enumerate(("first", "second"))
    )


def replay(fold):
    start = perf_counter()
    journey = Session.open(fold, "test")
    out = dict(
        single=journey.single.astype("B"),
        original=journey.regular.astype("B"),
        tokens=journey.panel.length,
    )
    cut = cutoffs(fold)
    rho = rho_for(fold)
    for style in ("history", "newest"):
        raw, value, main, tuned = [], [], [], []
        for j, state in enumerate(getattr(journey, style)):
            model = fitted(fold, style + str(j))
            bid = propose(
                Gate.prediction(model, state.x), state.has, 2 * j if style == "newest" else 0
            )
            raw.append(bid.choice)
            value.append(bid.score)
            main.append(bid.apply(rho / 2))
            tuned.append(bid.apply(cut[style, j]))
        for tag, values in (("offer", raw), ("prob", value), ("fixed", main), ("tuned", tuned)):
            out[style + "_" + tag] = np.column_stack(values)
    order = ordering(journey.panel.examples)
    a, b = pricing(fold, journey)
    inputs = tuple(
        z[order] for z in (a, b, journey.panel.x[:, 0], journey.panel.y[:, 0], journey.panel.length)
    )
    report = []
    for budget in BUDGETS:
        rule = Allocation("reserve", budget)
        level, slack = evaluate(rule, inputs)
        d = np.empty_like(level)
        d[order] = level
        spent = int(d @ out["tokens"])
        total = int(3 * out["tokens"].sum())
        if spent * 1000 > budget * total:
            raise ValueError("Exceeded the work budget")
        out[f"new_{budget}"] = d
        report.append(
            dict(
                fold=fold,
                budget=budget,
                used=spent,
                available=total,
                slack=slack,
                share=spent / total,
                early=int(sum(d == 1)),
                middle=int(sum(d == 2)),
                full=int(sum(d == 3)),
            )
        )
    np.savez_compressed(RESULTS / f"recall_{fold}_menu.npz", **out)
    write(f"recall_{fold}_spend", report)
    print("replay", fold, len(order), round(perf_counter() - start, 3), flush=True)


if __name__ == "__main__":
    for key in sys.argv[2:]:
        if sys.argv[1] in ("fit", "run"):
            fit(int(key))
        if sys.argv[1] in ("replay", "run"):
            replay(int(key))
        if sys.argv[1] not in ("fit", "replay", "run"):
            raise ValueError("Use fit, replay or run")
