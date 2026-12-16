"""Replay each invoice first. Keep answer labels behind the separate outcome audit."""

from time import perf_counter

import numpy as np

from src.outside_price import contrasts
from src.recheck_grade import (
    METRICS,
    champion,
    diagnosis,
    evaluate,
    outcome,
    primary,
    properties,
    registry,
)
from src.recheck_run import bid, serve
from src.vertex_study import verify

from .common import write
from .outside_tables import Review, identity
from .recheck_fit import READERS, Teacher, compare, responses, restore


def report(t, screen, sale, first, plan, ref):
    r = t.review
    i, j = t.c.r, sale.pick
    d = sale.full_read
    answer = np.where(d[:, None], r.full[i, j], first)
    score = evaluate(answer, r.hit[i, j], r.late, r.hard)
    delta = {f"delta_{k}": score[k] - ref[k] for k in METRICS}
    excess = max(0.0, -min(delta.values()) - 0.01)
    observed, state, correct = outcome(
        t.c.first, t.full[:, :, :2], screen.short[:, :2], t.win, sale
    )
    later = sale.visited[i, t.c.first]
    bill = dict(
        n=t.c.n,
        opening=int(sale.initial.sum()),
        full=int(sale.visited.sum()),
        full_tokens=int(t.c.full[sale.visited].sum()),
        layers=int(sale.layers.sum()),
        units=sale.layers.mean() / 12.0,
        waves=sale.rounds,
        again=int(later.sum()),
        deferred=int(sale.late.sum()),
        served_full=int(d.sum()),
        max_visits=int(sale.visited.sum(1).max() + 1),
    )
    if bill["layers"] != plan.probe.depth * bill["opening"] + 12 * bill["full_tokens"]:
        raise ArithmeticError("Wrong service bill")
    item = dict(
        **properties(plan),
        **bill,
        **score,
        **delta,
        excess=excess,
        **observed,
        **diagnosis(sale, state),
        requests=identity(sale.visited, sale.late),
        answers=identity(j, sale.quote),
    )
    return item, answer[:, 1], correct


def baseline(t):
    r = t.review
    i, j = t.c.r, t.win
    scores = evaluate(r.full[i, j], r.hit[i, j], r.late, r.hard)
    return dict(
        n=t.c.n,
        late_n=int(r.late.sum()),
        hard_n=int(r.hard.sum()),
        **scores,
        full_tokens=int(t.c.full.sum()),
        units=t.c.full.sum() / t.c.n,
    )


def effects(kept, cluster):
    pairs = list(primary())
    values = np.column_stack([kept[a.name][0] - kept[b.name][0] for a, b in pairs])
    stats = contrasts(values, cluster)
    return [
        dict(
            plan=a.name,
            control=b.name,
            delta=x[0],
            lo=x[1],
            hi=x[2],
            lo10=x[3],
            hi10=x[4],
            same_delta=float(kept[a.name][1].mean() - kept[b.name][1].mean()),
        )
        for (a, b), x in zip(pairs, stats, strict=True)
    ]


def selections(rows):
    out = [dict(group="all", choice="all", **champion(rows))]
    for key in ("kind", "route", "task", "cap"):
        for name in sorted({x[key] for x in rows}):
            sub = [v for v in rows if v[key] == name]
            out.append(dict(group=key, choice=name, **champion(sub)))
    return out


def trials(t, probe, reply, load, ref):
    """Batched model inference. share and cap may vary, while first observations are fixed."""
    x = t.inputs(probe, reply)
    c = t.c
    start = t.review.grade(reply)[c.r, c.first]
    prices = {}
    seen = {}
    expected_plan = {k.name for pair in primary() for k in pair}
    for plan in registry(probe):
        if plan.task not in prices:
            prices[plan.task] = bid(x, plan.task, load(plan.task))
        sale = serve(
            c.a,
            plan,
            lambda i, j, k: (x.short, x.opening),
            lambda i, j: (t.full[i, j], c.full[i, j]),
            lambda screen, k: prices[k],
            lambda z: compare(load("pair"), z),
            context=c,
        )
        row, y, exact = report(t, x, sale, start, plan, ref)
        key = plan.task, plan.cap, plan.premium
        if plan.route in ("score", "free"):
            past = seen.setdefault(key, row["requests"])
            if past != row["requests"]:
                raise ArithmeticError("Unmatched score control")
        if plan.route == "paired" and row["matches"] != row["available"]:
            raise ArithmeticError("Paired equality failed")
        yield row, (y, exact) if plan.name in expected_plan else None


def main():
    verify("RECHECK-GRADE-CODE.sha256")
    verify("OUTSIDE-PRICES.sha256")
    t = Teacher(Review("check"))
    ref = baseline(t)
    rows, kept = [], {}
    for kind in READERS:
        storage = {}

        def load(task, storage=storage, kind=kind):
            if task not in storage:
                storage[task] = restore(kind, task)
            return storage[task]

        for p, r in responses("check", kind):
            start = perf_counter()
            for item, record in trials(t, p, r, load, ref):
                if record is not None:
                    kept[item["name"]] = record
                rows.append(item)
            print(p, len(rows), round(perf_counter() - start, 3), flush=True)
    if len({x["name"] for x in rows}) != len(rows):
        raise ValueError("Duplicate policy")
    write("recheck_baseline", [ref])
    write("recheck_scores", rows)
    write("recheck_selection", selections(rows))
    write("recheck_effects", effects(kept, t.review.cluster))


if __name__ == "__main__":
    main()
