"""Charge only the earlier calls the causal display rule still requires."""

from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache

import numpy as np
import pandas as pd

from src.damage import loss
from src.damage_policy import LIMITS, orders
from src.pause import Visit, simple, walk

from .common import write
from .damage_inputs import records, reference, response, verify

DRAWS = 20000


def compare(family, item, data, grades):
    groups = defaultdict(Counter)
    info = {k: Visit(q.bag, q.abstain) for k, q in data.items()}
    risk = lru_cache(None)(loss)

    def bill(calls, step):
        if step not in calls or not calls or len(set(calls)) != len(calls):
            raise ArithmeticError("Invalid answer access")
        return dict(
            calls=len(calls),
            tokens=sum(data[j].tokens for j in calls),
            seconds=sum(data[j].seconds for j in calls),
            generated=sum(data[j].generated for j in calls),
            f1=float(grades[step]),
            abstain=int(info[step].abstained),
        )

    seq = orders(family)
    for order in seq:
        calls = []

        def read(k, calls=calls, order=order):
            if k not in order:
                raise ArithmeticError("Access to a different path")
            calls.append(k)
            return info[k]

        for rule in ("initial", "final", "until_known", "jump", "update"):
            calls.clear()
            k = simple(order, rule, read)
            groups[rule].update(bill(calls, k))
        for t in LIMITS:
            limit = Fraction(t, 100)
            calls.clear()
            full = walk(order, limit, read, False, risk)
            if calls != list(order):
                raise ArithmeticError("Missing complete replay")
            groups[f"all_{t}"].update(bill(calls, full[-1]))
            calls.clear()
            now = walk(order, limit, read, True, risk)
            if now != full or calls != list(order[: len(calls)]):
                raise ArithmeticError("A future access or different answer")
            groups[f"stop_{t}"].update(bill(calls, now[-1]))
            last = max([0] + [k for k in range(1, len(order)) if full[k] != full[k - 1]])
            if last >= len(calls):
                raise ArithmeticError("Invalid lower bound")
            groups[f"oracle_{t}"].update(bill(order[: last + 1], full[-1]))
    risk.cache_clear()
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


def summarize(table):
    known = {(x["family"], x["rule"]): float(x["final"]) for x in records("damage_summary")}
    summary = []
    paired = []
    for panel in ("given", "book", "found"):
        z = table[table.family == panel]
        cost = z.pivot(index=["book", "item"], columns="rule", values="seconds")
        count = cost.groupby(level=0).size().to_numpy()
        if len(count) != 19 or 37 in cost.index.get_level_values("book"):
            raise ValueError("Check study panels")
        seconds = cost.groupby(level=0).sum()
        draws = np.random.default_rng(95235).multinomial(
            len(count), np.ones(len(count)) / len(count), size=DRAWS
        )
        boots = draws @ seconds.to_numpy()
        for rule, t in z.groupby("rule"):
            refname = (
                "past_" + rule.split("_")[-1]
                if rule.startswith(("all_", "stop_", "oracle_"))
                else None
            )
            if refname and abs(t.f1.mean() - known[panel, refname]) > 1e-12:
                raise ArithmeticError("Earlier results not reproduced")
            summary.append(
                dict(
                    family=panel,
                    rule=rule,
                    n=len(t),
                    books=len(count),
                    **t.drop(columns=["family", "book", "item", "rule"]).mean().to_dict(),
                    total=t.seconds.sum(),
                )
            )
            if rule.startswith("stop_"):
                for ref in (
                    rule.replace("stop", "all"),
                    "until_known",
                    "final",
                    "initial",
                    rule.replace("stop", "oracle"),
                ):
                    values = (
                        boots[:, cost.columns.get_loc(ref)] / boots[:, cost.columns.get_loc(rule)]
                    )
                    lo, hi = np.quantile(values, [0.025, 0.975])
                    paired.append(
                        dict(
                            family=panel,
                            rule=rule,
                            against=ref,
                            draws=DRAWS,
                            ratio=cost[ref].sum() / cost[rule].sum(),
                            low=lo,
                            high=hi,
                        )
                    )
    return summary, paired


def main():
    rows = []
    for panel in ("given", "found"):
        refs = dict(reference(panel))
        for i, (item, data) in enumerate(response(panel)):
            grades = verify(panel, item, data, refs)
            for family in ("given", "book") if panel == "given" else ("found",):
                rows.extend(compare(family, item, data, grades))
            if i % 200 == 0:
                print(panel, i, flush=True)
    t = pd.DataFrame(rows)
    summary, effects = summarize(t)
    write("pause_summary", summary)
    write("pause_effects", effects)
    work = t.groupby(["family", "book", "rule"])
    raw = work.mean(numeric_only=True).drop(columns="item")
    raw["n"] = work.size()
    write("pause_books", raw.reset_index().to_dict("records"))
    print("verified", len(rows), flush=True)


if __name__ == "__main__":
    main()
