"""Resample paired article sums and redo every fixed comparison within each draw."""

from collections import defaultdict

import numpy as np

from .beacon import require
from .beacon_stats import DRAWS, benchmark, draws, envelope, interval, transforms
from .crossing import MAIN, summary
from .verdict_bounds import SETS
from .verdict_policy import COLLECTIONS, MATCH, ORDER, PANELS, PRIMARY

CONTRASTS = tuple(
    k
    for k in ORDER
    if k.endswith("_target") or k.startswith("same_") or k in ("two_guard", "two_mean", MAIN)
)


def expand(entries, panels, replicates=DRAWS):
    sizes = [len([r for r in entries[PRIMARY] if r["panel"] == p]) for p in panels]
    weights = draws(sizes, replicates)
    fixed = {k: transforms(entries[k], weights, ("f1",))["f1"] for k in SETS["adaptive_count"]}
    varied = {k: transforms(entries[k], weights, ("f1", "reads")) for k in CONTRASTS}
    for group in ("extended", "adaptive_count"):
        names = SETS[group]
        pools = [[k for k in names if int(k[-1]) == j] for j in range(9)]
        winners = [max(pool, key=lambda k: fixed[k][0]) for pool in pools]
        scores = np.column_stack([np.maximum.reduce([fixed[k] for k in pool]) for pool in pools])
        for key, row in varied.items():
            optimum, a, b, share = envelope(scores, row["reads"])
            i = a[0] if share[0] < 1 else b[0]
            j = b[0] if share[0] > 0 else a[0]
            yield dict(
                method=key,
                set=group,
                reads=row["reads"][0],
                left=winners[i],
                right=winners[j],
                share=share[0] if i != j else 0.0,
                alternative=optimum[0],
                **interval(row["f1"] - optimum),
            )


def report(articles, replicates=DRAWS):
    output = defaultdict(list)
    require(tuple(articles) == ORDER, "Missing reader")
    for section, panels in COLLECTIONS.items():
        local = {k: [r for r in rows if r["panel"] in panels] for k, rows in articles.items()}
        for name, rows in zip(
            ("intervals", "envelope", "paired", "decision"),
            benchmark(local, ORDER, replicates),
            strict=True,
        ):
            output[name].extend(dict(panel=section, **r) for r in rows)
        output["expanded"].extend(
            dict(panel=section, **r) for r in expand(local, panels, replicates)
        )
    return dict(output)


def overview(articles, logs, counts):
    table = {(r["panel"], r["method"]): r for r in logs}
    hist = {(r["panel"], r["method"]): r for r in counts}
    pairs = {(p, k) for p in PANELS for k in ORDER}
    require(
        len(logs) == len(counts) == len(pairs) and set(table) == set(hist) == pairs, "Missing work"
    )
    for section, panels in COLLECTIONS.items():
        for key in ORDER:
            parts = [p for p in articles[key] if p["panel"] in panels]
            marks = [table[p, key] for p in panels]
            n = sum(PANELS[k] for k in panels)
            frequencies = [sum(int(hist[p, key]["buy" + str(i)]) for p in panels) for i in range(9)]

            def total(k, marks=marks):
                return sum(int(row[k]) for row in marks)

            require(
                n == total("n") == sum(t["n"] for t in parts) == sum(frequencies)
                and total("paid") == sum(frequencies[1:])
                and total("first_two") == sum(frequencies[2:])
                and total("third") == sum(frequencies[3:])
                and sum(t["reads"] for t in parts)
                == total("reads")
                == sum(i * c for i, c in enumerate(frequencies))
                and total("tokens") == sum(t["tokens"] for t in parts)
                and total("old_unread") + total("old_paid") + total("new") == n,
                "Unreconciled service",
            )
            yield dict(
                panel=section,
                method=key,
                n=n,
                late_n=int(sum(t["n_late"] for t in parts)),
                hard_n=int(sum(t["n_hard"] for t in parts)),
                **summary(parts),
                **{f"buy{j}": v for j, v in enumerate(frequencies)},
                **{t: total(t) for t in ("old_unread", "old_paid", "new")},
                seconds=sum(float(r["seconds"]) for r in marks),
            )


def parity(rows, old):
    bank = {(v["panel"], v["method"]): v for v in rows}
    previous = {(v["panel"], v["method"]): v for v in old if v["method"] == MAIN}
    require(set(previous) == {(k, MAIN) for k in COLLECTIONS}, "No prior reference")
    for idx, b in previous.items():
        a = bank[idx]
        for k in ("n", "f1", "source", "hard", "late", "reads", "tokens", "equal"):
            require(abs(float(b[k]) - a[k]) < 1e-10, "Old outcome changed")
    for k in COLLECTIONS:
        main = bank[k, MATCH]
        for v in (bank[k, "same_plain"], bank[k, "same_fixed"]):
            require(
                all(
                    main[q] == v[q]
                    for q in ["n", "reads", "tokens", *(f"buy{i}" for i in range(9))]
                ),
                "Different charges at the same disclosure",
            )
