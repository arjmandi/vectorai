"""Fix all faithful and rescored choices on check only."""

import json
from dataclasses import asdict, replace

import pandas as pd

from src.rank_forecast import POINTS

from .common import write
from .reopening import FOCAL, ORIGINAL, PLAN, Cases, Plan


def select(table, ref):
    labels = {}
    keep = {}

    def add(tag, c):
        labels[tag] = c.name
        keep[c.name] = asdict(c)

    def first(tag, frame, measure):
        priority = [measure, "score", "reads", "tokens", "name"]
        order = [False, False, True, True, True]
        head = frame.sort_values(priority, ascending=order).iloc[0]
        c = Plan(head.rule, int(head.weight), float(head.cap), float(head.z), float(head.u))
        assert c.name == head["name"]
        add(tag, c)
        return c

    add("full", Plan("exhaustive", 0, 8))
    for k in FOCAL:
        add(k, Plan(k, 0, 3))
    for label, q in [
        ("reference", table[(table.z == ORIGINAL[0]) & (table.u == ORIGINAL[1])]),
        ("practical", table),
    ]:
        for d in POINTS:
            x = q[q.cap == d]
            result = first(f"{label}_balanced_{d:g}", x, "balanced")
            if d == 3.0:
                add(label + "_matching_full", Plan("exhaustive", 0, 8, result.z, result.u))
                for tag, group in [
                    (
                        "simple",
                        x[x.rule.isin(["bare", "steep", "loss", "leader", "income", "rare"])],
                    ),
                    ("untaught", x[x.rule.str.startswith("blind_")]),
                    ("direct", x[x.rule.str.startswith("response_")]),
                    ("law", x[x.rule.str.startswith("law_")]),
                ]:
                    first(label + "_" + tag, group, "balanced")
                add(label + "_same_untouched", replace(result, z=1.5, u=0.0))
                if result.rule.startswith("response_"):
                    add(
                        label + "_withheld",
                        replace(result, rule=result.rule.replace("response_", "blind_")),
                    )
        mask = True
        for key in ("f1", "hit", "late_f1", "hard_f1"):
            mask = mask & (q[key] >= ref[key] - 0.01)
        if mask.any():
            good = q[mask]
            best = first(label + "_entry", good[good.cap == good.cap.min()], "score")
            add(label + "_entry_full", replace(best, rule="exhaustive", cap=8, weight=0))
    x = table[(table.z == 1.5) & (table.u == 0) & (table.weight == 0)]
    for d in POINTS:
        best = first(f"faithful_{d:g}", x[x.cap == d], "match")
        if d == 3 and best.rule.startswith("response_"):
            add("faithful_withheld", replace(best, rule=best.rule.replace("response_", "blind_")))
    f = table[(table.z == 1.5) & (table.u == 0) & (table.cap == 3) & (table.weight == 0)]
    for k in sorted(f.rule.unique()):
        add("point_" + k, Plan(k, 0, 3))
    PLAN.write_text(json.dumps(dict(names=labels, options=keep), indent=2, sort_keys=True) + "\n")
    for tag in labels:
        if tag.endswith("_3") or tag.endswith("_entry"):
            print(tag, labels[tag], flush=True)


def run():
    work = Cases("check")
    full = work.purchase(Plan("exhaustive", 0, 8))
    status = next(work.endpoints(full, [ORIGINAL]))
    records = []
    before = dict(
        name="exhaustive", rule="exhaustive", weight=0, cap=8, **work.offer(full), **status
    )
    for k, w, d, active in work.entries():
        price = work.offer(active)
        for v in work.endpoints(active):
            tag = Plan(k, w, d, v["z"], v["u"]).name
            records.append(dict(name=tag, rule=k, weight=w, cap=d, **price, **v))
    write("reopening_search", [before, *records])
    select(pd.DataFrame(records), status)


if __name__ == "__main__":
    run()
