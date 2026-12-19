"""Independent answer grades, transitions between scales, and the cost of each deployment."""

from collections import defaultdict

import numpy as np

from .folio_score import summarize
from .horizon_menu import ALIASES, DIRECT, SCALES
from .horizon_policies import compare
from .match_score import budget, overall
from .velocity_window import tile_cost

LOADS = (1, 10, 100, 1000, 10000)


def transitions(article, by, gold, hard):
    target = np.asarray([r["logits"] for r in by["native"]]).argmax(1)
    old = {k: np.asarray([r["logits"] for r in by[k]]).argmax(1) for k in SCALES}
    rows = []
    for i, small in enumerate(SCALES):
        for large in SCALES[i + 1 :]:
            a, b = old[small], old[large]
            for label, y in (("human", gold), ("native", target)):
                row = dict(article=article, small=small, large=large, goal=label, n=len(y))
                for kind, subset in (("", np.ones_like(hard)), ("hard_", hard)):
                    x = (a == y) & subset
                    z = (b == y) & subset
                    row.update(
                        {
                            kind + "size": int(subset.sum()),
                            kind + "before": int(x.sum()),
                            kind + "after": int(z.sum()),
                            kind + "gained": int((z & ~x).sum()),
                            kind + "lost": int((x & ~z).sum()),
                            kind + "changed": int(((a != b) & subset).sum()),
                        }
                    )
                    if int(z.sum()) - int(x.sum()) != int((z & ~x).sum()) - int((x & ~z).sum()):
                        raise ArithmeticError("Inconsistent transition")
                rows.append(row)
    return rows


def grade_article(x, by, q, service, truth, indices):
    rows = summarize(x, truth, indices)
    extra = {z["name"]: z for z in service}
    if set(extra) != set(ALIASES) - {"tile"}:
        raise ArithmeticError("Incomplete adaptive schedule")
    for r in rows:
        k = r["name"]
        if k in extra:
            t = extra[k]
            ops = t["mac"]
            if t["n"] != r["n"] or t["exits"] != sum(y["stop"] < 36 for y in by[k]):
                raise ArithmeticError("Wrong service population")
            stops = t["depth"]
            decisions = t["decisions"]
            skipped = t["skipped"]
            exits = t["exits"]
            debit = t["debit"]
        else:
            if k == "tile":
                ops = int(tile_cost(q).sum())
            else:
                ops = sum(budget(r, t["n"]) for t in by[k])
            decisions = skipped = 0
            debit = 0.0
            stops = r["n"] * (r["stop"] if r["mode"] == "early" else 36)
            exits = r["n"] if r["mode"] == "early" else 0
        r.update(
            mac=int(ops),
            depth=stops,
            decisions=decisions,
            skipped=skipped,
            exits=exits,
            debit=debit,
        )
    return rows


def pages(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["name"]].append(r)
    return by


def timed(rows, calls, edges):
    result = overall(rows, calls)
    groups = pages(rows)
    for r in result:
        name = r["name"]
        records = groups[name]
        difficult = [t for t in records if t["hard_n"]]
        books = r["books"]
        lo = sum(x["depth"] for x in records)
        r.update(
            mean_mb=r["bytes"] / books * 1e-6,
            largest_mb=max(t["bytes"] for t in records) * 1e-6,
            mean_kept=r["kept"] / books,
            story_accuracy=sum(t["correct"] / t["n"] for t in records) / books,
            story_agreement=sum(t["same"] / t["n"] for t in records) / books,
            story_hard=sum(t["hard_correct"] / t["hard_n"] for t in difficult) / len(difficult)
            if difficult
            else "",
            hard_stories=len(difficult),
            mean_depth=lo / r["n"],
            average_debit=sum(t["debit"] for t in records) / books,
            **{
                k: sum(t[k] for t in records)
                for k in ("decisions", "skipped", "exits", "same", "correct", "hard_correct")
            },
        )
    adaptive = []
    for v in result:
        if v["name"] in ALIASES[1:]:
            spec = {**v, "ops": v["mac"]}
            adaptive.append(dict(name=v["name"], **compare(spec, edges)))
    return result, adaptive


def prices(rows, summary):
    groups = pages(rows)
    charges = []
    for name in sorted(groups):
        block = groups[name]
        fixed = sum(x["bill"] for x in block)
        marginal = sum(x["serve"] / x["n"] for x in block)
        measured = sum(x["serve"] for x in block)
        charges.append(
            dict(
                name=name,
                kind="observed",
                requests=sum(r["n"] for r in block),
                setup=fixed,
                serving=measured,
                wall=fixed + measured,
            )
        )
        for k in LOADS:
            charges.append(
                dict(
                    name=name,
                    kind=f"{k}_per_story",
                    requests=len(block) * k,
                    setup=fixed,
                    serving=k * marginal,
                    wall=fixed + k * marginal,
                )
            )
    lookup = {r["name"]: r for r in summary}
    ref = lookup["native"]
    pairs = []
    for kind in sorted({v["kind"] for v in charges}):
        section = {v["name"]: v for v in charges if v["kind"] == kind}
        for target in sorted(lookup):
            for gap in (0.0, 0.01):

                def eligible(name, gap=gap):
                    return all(
                        lookup[name][key] + gap + 1e-15 >= ref[key] for key in ("accuracy", "hard")
                    )

                for family, pool in (("direct", DIRECT), ("all", tuple(lookup))):
                    names = [k for k in pool if eligible(k) and k != target]
                    contender = min(names, key=lambda t: (section[t]["wall"], t)) if names else None
                    cost = section[target]["wall"]
                    winning = section[contender]["wall"] if contender else None
                    pairs.append(
                        dict(
                            name=target,
                            kind=kind,
                            tolerance=gap,
                            competitors=family,
                            choices=len(names),
                            eligible=int(eligible(target)),
                            alternative=contender or "",
                            total=cost,
                            other_cost=winning if winning else "",
                            ratio=winning / cost if winning else "",
                            twice=int(bool(winning) and winning >= 2 * cost and eligible(target)),
                        )
                    )
    return charges, pairs


def movement(rows):
    by = defaultdict(list)
    for t in rows:
        by[t["small"], t["large"], t["goal"]].append(t)
    out = []
    for (a, b, goal), group in sorted(by.items()):
        numbers = {
            k: sum(x[k] for x in group)
            for k in group[0]
            if k not in ("article", "small", "large", "goal")
        }
        out.append(dict(small=a, large=b, goal=goal, stories=len(group), **numbers))
    return out
