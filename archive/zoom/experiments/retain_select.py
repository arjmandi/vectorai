"""Select protected display objectives on the original development documents."""

import json
from time import perf_counter

import numpy as np

from src.clause_data import ROOT, read
from src.elastic import LIMITS, measure, weight
from src.hinge_plan import decide, prices
from src.marker_plan import panels
from src.opinion_buy import order
from src.retain import OTHER, choices, compare_one, success

from .common import write
from .hinge_order import settings
from .marker_fit import DEV, stored
from .marker_inputs import cache

OUT = ROOT / "output" / "retain.json"
METRICS = (
    "coverage",
    "small",
    "medium",
    "large",
    "hit",
    "recall",
    "blank",
    "one",
    "many",
    "many_hit",
    "all_hit",
    "all_blank",
    "lost_hit",
    "lost_view",
    "words",
)
COUNTS = (
    "mentioned",
    "multiple",
    "views",
    "first",
    "first_hits",
    "any_loss",
    "new_hit",
    "empty",
    "all_empty",
    "words",
    "new_views",
    "lost_views",
    "spent",
    "relevant",
    "deferred",
    "silent",
    "unsupported",
    "prior_hit",
    "estimate",
    "bound",
    "remaining",
)


def selected():
    return json.loads(OUT.read_bytes())


def development():
    b = read("dev")
    a = b.marks()
    f = stored(DEV)
    prep = stored(cache("dev"))
    groups = panels(b, prep, order(b.text))
    method = settings()["selected"]["rule"]
    rules = [method]
    seen = decide(groups, prep, f, 16, rules, prices(b, f, rules))[method].shown
    p = np.where(seen, f["continuous"], f["plain"]).reshape(a.marked.shape)
    return b, a, p


def measures(p, cost, marked, sets):
    """Accumulate per document. No observations enter the planner through this function."""
    m = marked.sum(0)
    titles = m > 0
    size = int(titles.sum())
    multi = m > 1
    n = int(multi.sum())
    score = (sets & marked[None, None]).sum(2)
    hit = score > 0
    yes = (score == m[None, None]) & titles
    first = hit[:, 0]
    complete = yes.sum((1, 2))
    empty = ~sets.any(2)
    gap = (score[:, 0] / np.maximum(m, 1)).sum(1)
    words = (sets * cost[None, None, :, None]).sum(2)
    x = weight(p)
    prob = success((x[None, None] * sets).sum(2))
    initial = prob[:, 0]
    ratios = np.divide(initial, initial[0], out=np.ones_like(initial), where=initial[0] > 0)
    figures = dict(
        coverage=(complete, 3 * size),
        small=(yes[:, 0].sum(1), size),
        medium=(yes[:, 1].sum(1), size),
        large=(yes[:, 2].sum(1), size),
        hit=(first.sum(1), size),
        recall=(gap, size),
        blank=((empty[:, 0] & titles).sum(1), size),
        one=(yes[:, :, m == 1].sum((1, 2)), 3 * (size - n)),
        many=(yes[:, :, multi].sum((1, 2)), 3 * n),
        many_hit=(first[:, multi].sum(1), n),
        all_hit=(hit.sum((1, 2)), 3 * size),
        all_blank=((empty & titles).sum((1, 2)), 3 * size),
        lost_hit=((~first & first[0]).sum(1), size),
        lost_view=((~yes & yes[0]).sum((1, 2)), 3 * size),
        words=(words.sum((1, 2)), 3 * len(m)),
    )
    if tuple(figures) != METRICS:
        raise ValueError("Check outcome table")
    loc = np.column_stack([v for v, _ in figures.values()])
    den = np.array([v for _, v in figures.values()])
    record = np.column_stack(
        [
            np.full(len(sets), size),
            np.full(len(sets), n),
            complete,
            yes[:, 0].sum(1),
            first.sum(1),
            (~first & first[0]).sum(1),
            (first & ~first[0]).sum(1),
            (empty[:, 0] & titles).sum(1),
            (empty & titles).sum((1, 2)),
            words.sum((1, 2)),
            (yes & ~yes[0]).sum((1, 2)),
            (~yes & yes[0]).sum((1, 2)),
            words[:, 0].sum(1),
            words[:, 0, titles].sum(1),
            (titles & empty[:, -1]).sum(1),
            words[:, 0, ~titles].sum(1),
            (titles & ~first & ~empty[:, 0]).sum(1),
            initial[0].sum() * np.ones(len(sets)),
            initial.sum(1),
            ratios.min(1),
            (empty[:, 0] & ~empty[0, 0]).sum(1),
        ]
    )
    if record.shape[1] != len(COUNTS):
        raise ValueError("Check count table")
    return loc, den, record


def process(b, a, p, options, extra=OTHER):
    if p.min() <= 0 or p.max() >= 1:
        raise ValueError("Positive and uncertain forecasts required")
    start = perf_counter()
    labels = (*extra, *options.keys())
    if labels[0] != "fixed":
        raise ValueError("The fixed view must be supplied first")
    store = np.empty((len(b), len(labels), len(METRICS)))
    den = np.empty((len(b), len(METRICS)))
    record = np.empty((len(b), len(labels), len(COUNTS)))
    analysis = []
    for i, r in enumerate(b.rows):
        c = b.words[r]
        out = list(compare_one(p[r], c, options, extra))
        if tuple(item[0] for item in out) != labels:
            raise ValueError("Policies arrived out of order")
        series = np.stack([m for _, m, _ in out])
        fees = measure(series.reshape(len(labels) * 3, len(c), len(b.keys)), c).reshape(
            len(labels), 3, -1
        )
        if (
            (fees > 4 * LIMITS[None, :, None]).any()
            or np.any(fees.sum(2) > fees[0].sum(1))
            or (series[:, :-1] & ~series[:, 1:]).any()
        ):
            raise ValueError("Invalid invoice")
        store[i], den[i], record[i] = measures(p[r], c, a.marked[r], series)
        for tag, _, fit in out:
            if fit is not None:
                analysis.append(
                    dict(
                        doc=i,
                        rule=tag,
                        paid=fit.widths.sum(),
                        lower=fit.lower,
                        value=fit.value,
                        upper=fit.upper,
                        price=fit.price,
                        items=fit.items,
                        kept=fit.kept,
                        states=fit.states,
                    )
                )
        if (i + 1) % 10 == 0 or i + 1 == len(b):
            print("done", i + 1, len(b), len(labels), round(perf_counter() - start, 2), flush=True)
    return labels, store, den, record, analysis


def summary(labels, store, den, record, mask):
    total = record[mask].sum(0)
    total[:, COUNTS.index("bound")] = record[mask, :, COUNTS.index("bound")].min(0)
    means = store[mask].sum(0) / den[mask].sum(0)
    options = choices()
    for i, k in enumerate(labels):
        rule = options.get(k)
        stats = dict(zip(COUNTS, total[i], strict=True))
        values = dict(zip(METRICS, means[i], strict=True))
        stats["total_words"] = stats.pop("words")
        yield dict(
            rule=k,
            power=None if rule is None else rule.power,
            bonus=None if rule is None else rule.bonus,
            floor=None if rule is None else rule.floor,
            **stats,
            **values,
        )


def select(table):
    by_key = {r["rule"]: r for r in table}
    options = choices()
    maximum = by_key["fixed"]["empty"]
    minimum = by_key["reserve"]["first_hits"]

    def pick(keys):
        def rank(k):
            r = by_key[k]
            excess = max(r["empty"] - maximum, 0) + max(minimum - r["first_hits"], 0)
            return excess, -r["views"], -r["first_hits"], -r["recall"], k

        label = min(keys, key=rank)
        return dict(rule=label, qualified=bool(rank(label)[0] == 0), eligible=len(keys))

    chosen = {}
    groups = dict(
        primary=[k for k, q in options.items() if q.power == 100 and q.floor > 0],
        control=[k for k, q in options.items() if q.power != 100 and q.floor != 0]
        + ["cheapest", "anchorlog", "reserve"],
        direct=[k for k, q in options.items() if q.power == 50 and q.floor != 0],
        nobonus=[k for k, q in options.items() if q.power == 100 and q.bonus == 0 and q.floor > 0],
        any=[k for k, q in options.items() if q.floor == -1],
        free=[k for k, q in options.items() if q.floor == 0],
    )
    for v in (0, 25, 50, 200, 400):
        groups["direct" + str(v)] = [k for k, q in options.items() if q.power == v and q.floor != 0]
    for k, names in groups.items():
        chosen[k] = pick(names)
    return chosen


def run():
    b, a, p = development()
    labels, store, den, record, analysis = process(b, a, p, choices())
    table = list(summary(labels, store, den, record, np.ones(len(b), bool)))
    spec = select(table)
    print("choice", spec, flush=True)
    text = json.dumps(spec, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if OUT.exists() and OUT.read_text() != text:
        raise ArithmeticError("Prior decision changed")
    OUT.write_text(text)
    write("retain_choice", table)
    write("retain_work_dev", analysis)


if __name__ == "__main__":
    run()
