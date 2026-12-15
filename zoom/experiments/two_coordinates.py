"""Transport existing quotations, then evaluate predicted reads. No question text is exported."""

from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.two_coordinates import (
    Surface,
    carry,
    evaluate,
    forced,
    interval,
    largest_overlap,
    merge,
    substring,
)
from src.two_scoring import surface
from src.twowiki import separated

from .common import write
from .two_cross import full, records
from .two_stats import draw, population
from .two_titles import december, tasks

LEVELS = (*range(17), 20)
RULES = ("ordinal", "similar", "first", "unique", "enclosed", "tight", "variable", "fixed")
FIELDS = ("support", "plain", "adaptive")


def safe(source, j):
    if 0 <= j < len(source.lines) and source.lines[j]:
        return source.locate(j)
    return None


def portable(old, new, j):
    x, y = carry(old, new, j)
    n = len(old.compact)
    text = old.lines[j]
    d = (n - 1).bit_length()
    yield "ordinal", safe(new, j), 0
    yield "similar", largest_overlap(new, text), 0
    yield "first", substring(new, text), 0
    yield "unique", substring(new, text, unique=True), 0
    yield "enclosed", new.enclosing((x, y)), 0
    yield "tight", (x, y), 2 * d
    left = forced(x, n)
    right = forced(y - 1, n)
    yield "variable", (interval(x, y, n, left)[0], interval(x, y, n, right)[1]), left + right
    yield "fixed", interval(x, y, n, d), 2 * d
    for level in LEVELS:
        yield f"d{level}", interval(x, y, n, level), 2 * level


def same(x, y):
    return {t: merge(v) for t, v in x.items()} == {t: merge(v) for t, v in y.items()}


def as_view(table, items, other=None, expand=False):
    out = defaultdict(list)
    rejected = 0
    for name, j in items:
        s = table[name]
        h = safe(s, j)
        if h is None or (other is not None and s.compact != other[name].compact):
            rejected += 1
            continue
        out[name].append(other[name].enclosing(h) if expand else h)
    return out, rejected


def source(old, new, key):
    counter = Counter(
        addresses=len(key),
        compatible=0,
        changed=0,
        shift=0,
        missing=0,
        empty=0,
        different=0,
        repeated=0,
    )
    facts = defaultdict(list)
    views = {k: defaultdict(list) for k in (*RULES, *(f"d{d}" for d in LEVELS))}
    per = defaultdict(Counter)
    for t, j in sorted(key):
        a, b = old[t], new[t]
        if a.compact != b.compact:
            counter["different"] += 1
            continue
        if safe(a, j) is None:
            counter["empty"] += 1
            continue
        counter["compatible"] += 1
        exact = a.locate(j)
        facts[t].append(exact)
        counter["missing"] += int(safe(b, j) is None)
        counter["shift"] += int(safe(b, j) != exact)
        counter["changed"] += int(safe(b, j) is None or b.lines[j] != a.lines[j])
        for method, h, charge in portable(a, b, j):
            row = per[method]
            row["address_exact"] += int(h == exact)
            row["address_returned"] += int(h is not None)
            row["bits"] += charge
            if h is not None:
                views[method][t].append(h)
            if method == "unique" and h is None:
                counter["repeated"] += 1
    return facts, counter, per, views


def pair(before, after, key, old, new, facts):
    row = {}
    for kind in FIELDS:
        a, b = full(before, kind), full(after, kind)
        v, missing_a = as_view(old, a, new)
        w, missing_b = as_view(new, b, old)
        y, rejected = as_view(old, a, new, True)
        u, bad = as_view(new, a, old)
        row[f"{kind}_moves"] = int(a != b)
        row[f"{kind}_display_moves"] = int(not same(v, w))
        row[f"{kind}_ordinal_bad"] = bad
        for label, shown, lost in [
            ("tight", v, missing_a),
            ("enclosed", y, rejected),
            ("ordinal", u, bad),
            ("new", w, missing_b),
        ]:
            for tag, value in dict(rejected=lost, **evaluate(shown, facts)).items():
                row[f"{kind}_{label}_{tag}"] = value
        for k, answer in (("old", a), ("new", b)):
            row[f"{kind}_{k}_em"] = int(answer == key)
    return row


def handle():
    older, newer = records("dec"), records("apr")
    totals = Counter()
    tallies = defaultdict(Counter)
    examples = []
    for i, (raw, (q, candidates), dec, apr) in enumerate(
        zip(december("dev"), tasks("dev"), older, newer, strict=True)
    ):
        p, key = separated(raw)
        if not (p.qid == dec["q"] and q.qid == apr["q"]):
            raise ValueError("Unmatched predictions")
        if p.question != q.question or set(p.titles) != set(q.titles) or key != candidates:
            totals["unpaired"] += 1
            continue
        a, b = surface(p), surface(q)
        old = {t: Surface.from_lines(v) for t, v in a.items()}
        new = {t: Surface.from_lines(v) for t, v in b.items()}
        flags = sum(old[t].compact != new[t].compact for t in a)
        truth, counts, per, views = source(old, new, key)
        totals.update(counts)
        totals.update(questions=1, articles=len(a), unmatched=flags)
        if counts["compatible"] != len(key):
            totals.update(rejected=1)
            continue
        obs = pair(dec, apr, key, old, new, truth)
        for method, shown in views.items():
            metrics = evaluate(shown, truth)
            tally = tallies[method]
            tally.update(per[method])
            tally.update(metrics)
            tally.update(n=1, addresses=len(key))
            if method in ("tight", "variable", "fixed") and not metrics["exact"]:
                raise ArithmeticError("Lossy exact transport")
            if method.startswith("d") and metrics["missing"]:
                raise ArithmeticError("Truncated position")
            if method == "ordinal":
                obs["ordinal_error"] = int(not metrics["exact"])
            if method == "enclosed":
                obs["extra"] = metrics["extra"]
        examples.append(
            dict(
                index=i,
                type=raw["type"],
                first=int(all(j == 0 for t, j in key)),
                changed_article=sum(a[t] != b[t] for t in {t for t, j in key}),
                **counts,
                **obs,
            )
        )
        if (i + 1) % 2048 == 0:
            print(i + 1, dict(totals), flush=True)
    print("counts", totals)
    write("twowiki_coordinates_check", [dict(unpaired=0, rejected=0) | totals])
    write(
        "twowiki_coordinates_rules",
        [
            dict(
                rule=k,
                **c,
                em=c["exact"] / c["n"],
                mean_f1=c["f1"] / c["n"],
                mean_recall=c["recall"] / c["n"],
                mean_precision=c["precision"] / c["n"],
            )
            for k, c in tallies.items()
        ],
    )
    return pd.DataFrame(examples)


def summarize(df):
    support = df.support_old_em * 2 + df.support_new_em
    pa = population("apr")[0].iloc[df["index"]]
    if not np.array_equal(pa["first"], df["first"]):
        raise ValueError("Mismatched strata")
    masks = {
        "all": np.ones(len(df), bool),
        "stable": df["shift"] == 0,
        "shift": df["shift"] != 0,
        "missing": df.missing != 0,
        "enlarged": df.extra > 0,
        "unchanged_article": df.changed_article == 0,
        **{v: df.type == v for v in sorted(set(df.type))},
        **{f"status_{a}{b}": support == 2 * a + b for a in range(2) for b in range(2)},
        **{
            f"first_{a}_shift_{b}": (df["first"] == a) & ((df["shift"] > 0) == b)
            for a in range(2)
            for b in range(2)
        },
    }
    out = []
    gains = {}
    for group, mask in masks.items():
        tab = df[mask]
        for kind in FIELDS:
            pre = kind + "_"
            for mode in ("tight", "enclosed", "ordinal", "new"):
                row = tab.filter(regex=f"^{pre}{mode}_").mean()
                suffix = {
                    k.removeprefix(pre + mode + "_"): v
                    for k, v in row.items()
                    if not k.endswith(("_em", "_bad"))
                }
                delta = tab[pre + "moves"]
                changed = tab[pre + "display_moves"]
                out.append(
                    dict(
                        group=group,
                        model=kind,
                        view=mode,
                        n=len(tab),
                        same_index_diff_text=((1 - delta) * changed).sum(),
                        diff_index_same_text=(delta * (1 - changed)).sum(),
                        ordinal_flip=delta.sum(),
                        text_flip=changed.sum(),
                        old=tab[pre + "old_em"].sum(),
                        new=tab[pre + "new_em"].sum(),
                        shifted=(tab["shift"] > 0).sum(),
                        **suffix,
                    )
                )
            if group != "all":
                continue
            for alt in ["tight", "enclosed", "ordinal"]:
                for metric in ("exact", "f1", "complete", "shown"):
                    x = tab[f"{pre}{alt}_{metric}"] - tab[f"{pre}new_{metric}"]
                    gains[kind, alt, "new", metric] = x.to_numpy()
            gains[kind, "old", "new", "em"] = (tab[pre + "old_em"] - tab[pre + "new_em"]).to_numpy()
    write("twowiki_coordinates_transfer", out)
    data = np.column_stack([np.ones(len(df)), *gains.values()])
    grouped = pd.DataFrame(data).groupby(pa.component.to_numpy()).sum().to_numpy()
    draws = np.vstack(list(draw(grouped, 3451)))
    low, high = np.quantile(draws, (0.025, 0.975), axis=0)
    write(
        "twowiki_coordinates_effects",
        [
            dict(
                model=k[0],
                left=k[1],
                right=k[2],
                score=k[3],
                change=v.mean(),
                low=x,
                high=y,
                improved=(v > 0).sum(),
                declined=(v < 0).sum(),
            )
            for (k, v), x, y in zip(gains.items(), low, high, strict=True)
        ],
    )


if __name__ == "__main__":
    data = handle()
    data.to_csv(RESULTS / "twowiki_coordinates_cases.csv", index=False)
    summarize(data)
