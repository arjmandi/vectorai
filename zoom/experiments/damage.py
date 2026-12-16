"""Replay all 24 reading orders per four-source question and the three nested retrievals."""

from collections import Counter, defaultdict
from fractions import Fraction
from time import perf_counter

import numpy as np
import pandas as pd

from src.damage import compute
from src.damage_policy import (
    TOLERANCE,
    choices,
    diagnostic,
    edges,
    orders,
    pattern,
    relatives,
    similarity,
)

from .common import write
from .damage_inputs import reference, response, verify

DRAWS = 20000


def audit(bags, panel):
    details = {}
    related = relatives(panel)
    risk = {(i, i): Fraction(0) for i in bags}
    sim = similarity(bags, related)
    for i, j in related:
        for a, b in [(i, j), (j, i)]:
            sharp, relaxed, lower, upper, witness = compute(bags[a], bags[b], True)
            risk[a, b] = sharp.value
            if (
                not lower <= sharp.value <= relaxed.value <= upper <= 1
                or sharp.length != witness.total()
                or sharp.overlap != (Counter(bags[b]) & witness).total()
            ):
                raise ArithmeticError("Wrong boundary")
            if a == i:
                details[a, b] = (sharp, relaxed, lower, upper)
    return details, risk, sim


def comparisons(panel, item, sample, grades, detail):
    for i, j in edges(panel):
        sharp, relaxed, lower, upper = detail[i, j]
        gap = grades[i] - grades[j]
        if gap > sharp.value:
            raise ArithmeticError("Unsafe update")
        yield dict(
            panel=panel,
            book=item // 100000,
            item=item,
            old=i,
            new=j,
            abstain=int(sample[i].abstain),
            withdraw=int(sample[j].abstain),
            old_words=len(sample[i].bag),
            new_words=len(sample[j].bag),
            lower=float(lower),
            risk=float(sharp.value),
            numerator=sharp.value.numerator,
            denominator=sharp.value.denominator,
            length=sharp.length,
            overlap=sharp.overlap,
            relaxed=float(relaxed.value),
            jaccard=float(upper),
            under=int(lower < sharp.value),
            loose=int(relaxed.value > sharp.value),
            safe=int(sharp.value == 0),
            changed=int(sample[i].text != sample[j].text),
            drop=float(max(Fraction(), gap)),
            gain=float(max(Fraction(), -gap)),
            missed=int(gap > lower),
            tight=int(gap == sharp.value and gap > 0),
        )


def paths(family, item, sample, grades, risk, sim):
    abstain = {k: z.abstain for k, z in sample.items()}
    text = {k: z.text for k, z in sample.items()}
    groups = defaultdict(Counter)
    seq = orders(family)
    for order in seq:
        solutions = choices(order, abstain, risk, sim)
        solutions["oracle"] = diagnostic(order, grades)
        bill = {
            s: sum(getattr(sample[j], s) for j in order) for s in ("tokens", "generated", "seconds")
        }
        for name, history in solutions.items():
            cap = TOLERANCE.get(name)
            z = pattern(order, history, grades, risk, text, cap)
            if name.startswith("past_") and (z["excess"] or z["violated"]):
                raise ArithmeticError("A certified path exceeded its limit")
            if name == "oracle" and z["falls"]:
                raise ArithmeticError("Best answer got worse")
            groups[name].update(
                {
                    **z,
                    **bill,
                    "abstain": int(abstain[history[-1]]),
                    "calls": len(order),
                    "expanded": sum(
                        grades[u] > 0 and grades[v] > grades[u]
                        for u, v in zip(history[:-1], history[1:], strict=True)
                    ),
                }
            )
    return [
        dict(
            family=family,
            book=item // 100000,
            item=item,
            rule=k,
            orders=len(seq),
            **{name: value / len(seq) for name, value in z.items()},
        )
        for k, z in groups.items()
    ]


def compare(t):
    effects = []
    groups = []
    for f in ("given", "book", "found"):
        table = t[t.family == f]
        pivot = table.pivot(index=["book", "item"], columns="rule", values="final")
        size = pivot.groupby(level=0).size().to_numpy()
        total = pivot.groupby(level=0).sum()
        if len(size) != 19 or 37 in total.index:
            raise ValueError("Check work groups")
        rng = np.random.default_rng(625047)
        draws = rng.multinomial(len(size), np.ones(len(size)) / len(size), size=DRAWS)
        boots = (draws @ total.to_numpy()) / (draws @ size)[:, None]
        for rule in pivot.columns:
            groups.append(
                dict(
                    family=f,
                    rule=rule,
                    n=len(pivot),
                    books=len(size),
                    **table[table.rule == rule]
                    .drop(columns=["family", "book", "item", "rule"])
                    .mean()
                    .to_dict(),
                )
            )
            for ref in ("first", "latest", "last_known", "consensus", "oracle"):
                if rule == ref:
                    continue
                d = boots[:, pivot.columns.get_loc(rule)] - boots[:, pivot.columns.get_loc(ref)]
                low, high, adjlo, adjhi = np.quantile(d, [0.025, 0.975, 0.025 / 4, 1 - 0.025 / 4])
                primary = rule == "past_0" and ref in ("first", "latest") and f != "book"
                effects.append(
                    dict(
                        family=f,
                        rule=rule,
                        against=ref,
                        estimate=(pivot[rule] - pivot[ref]).mean(),
                        low=low,
                        high=high,
                        trials=DRAWS,
                        primary=int(primary),
                        adjusted_low=adjlo if primary else "",
                        adjusted_high=adjhi if primary else "",
                    )
                )
    if sum(t["primary"] for t in effects) != 4:
        raise ArithmeticError("Missing simultaneous comparison")
    return groups, effects


def main():
    before = perf_counter()
    pairs = []
    runs = []
    for panel in ("given", "found"):
        labels = dict(reference(panel))
        for k, (item, sample) in enumerate(response(panel)):
            bags = {i: z.bag for i, z in sample.items()}
            details, risk, sim = audit(bags, panel)
            grades = verify(panel, item, sample, labels)
            for pair, amount in risk.items():
                a, b = pair
                if grades[a] - grades[b] > amount:
                    raise ArithmeticError("Incompatible reference")
            pairs.extend(comparisons(panel, item, sample, grades, details))
            for family in ("given", "book") if panel == "given" else ("found",):
                runs.extend(paths(family, item, sample, grades, risk, sim))
            if k % 200 == 0:
                print(panel, k, round(perf_counter() - before, 3), flush=True)
    table = pd.DataFrame(runs)
    if len(table) != 20 * (464 * 2 + 1366) or len(pairs) != 464 * 32 + 1366 * 2:
        raise ArithmeticError("Check orders")
    summary, effects = compare(table)
    write("damage_edges", pairs)
    write("damage_summary", summary)
    write("damage_effect", effects)
    work = table.groupby(["family", "rule", "book"])
    means = work.mean(numeric_only=True).drop(columns="item")
    means["n"] = work.size()
    write("damage_books", means.reset_index().to_dict("records"))
    print("verified", len(pairs), len(table), round(perf_counter() - before, 3), flush=True)


if __name__ == "__main__":
    main()
