"""Independent receipts, whole-article uncertainty and the fixed order controls."""

from collections import defaultdict

import numpy as np

from .beacon import require
from .beacon_stats import DRAWS, METRICS, QUALITY, benchmark, draws, envelope, interval, transforms
from .channel import pack_policy, unpack_policy
from .crossing import DEPTH, summary
from .menu_bound import SCALE, Problem, check
from .tilt_trial import EXPANDED, FIXED, KNOWN, MATCH, ORDER, SAME
from .verdict_policy import COLLECTIONS, NEW, PANELS

SETS = {"original": DEPTH, "extended": (*DEPTH, *NEW), "all": EXPANDED}


def task(z):
    panel = z["panel"]
    n = sum(PANELS[k] for k in COLLECTIONS[panel])
    d = z["counts"]
    require(
        z["scale"] == SCALE
        and tuple(z["names"]) == EXPANDED
        and len(z["columns"]) == len(EXPANDED)
        and len(d) == 4
        and d[0] == d[1] == n
        and all(type(t) is int and 0 < t <= n for t in d),
        "Wrong comparison",
    )
    costs = {}
    for k, row in zip(EXPANDED, z["columns"], strict=True):
        depth = int(k[-1])
        require(
            len(row) == 5
            and all(type(v) is int for v in row)
            and row[0] == n * depth * SCALE
            and all(abs(q) <= m * SCALE for q, m in zip(row[1:], d, strict=True)),
            "Wrong totals",
        )
        costs[k] = row
        if depth in (0, 8):
            ref = ("utility_" if k in NEW else "tilt_" if k in FIXED else "") + "retrieval_" + k[-1]
            require(row == costs[ref], "Fixed orders disagree at endpoint")
    require(not any(costs["retrieval_8"][1:]), "Wrong exhaustive reference")
    return Problem([z["columns"]], tuple(v * SCALE // 100 for v in d))


def proof(panel, counts, columns):
    from .channel_polish import optimize
    from .menu_search import solve

    panels = COLLECTIONS[panel]
    d = [sum(counts[k][i] for k in panels) for i in range(4)]
    v = [[sum(columns[k][name][i] for k in panels) for i in range(5)] for name in EXPANDED]
    z = dict(panel=panel, names=list(EXPANDED), columns=v, counts=d, scale=SCALE)
    p = task(z)
    result, weights, prices = solve(p, EXPANDED.index("retrieval_8"))
    if not result.exact:
        result, weights, prices, _ = optimize(p, weights)
    z.update(pack_policy(weights, prices))
    return z


def audit(proofs, previous, articles):
    limits = []
    shares = []
    require([z["panel"] for z in proofs] == list(COLLECTIONS), "Missing prices")
    for record in proofs:
        panel = record["panel"]
        p = task(record)
        weights, prices = unpack_policy(record)
        witness = check(p, weights, prices)
        require(witness.exact, "Nonzero cost gap")
        d = record["counts"]
        for name, c in zip(EXPANDED, record["columns"], strict=True):
            rows = [r for r in articles[name] if r["panel"] in COLLECTIONS[panel]]
            require(
                (
                    sum(t["n"] for t in rows),
                    sum(t["n_late"] for t in rows),
                    sum(t["n_hard"] for t in rows),
                )
                == (d[0], d[2], d[3])
                and sum(t["reads"] for t in rows) * SCALE == c[0],
                "Bad work",
            )
            for key, x in zip(QUALITY, c[1:], strict=True):
                require(
                    abs(x / SCALE + sum(t[key] for t in rows)) < 1e-8, "Article totals disagree"
                )
        old = next(r for r in previous if r["panel"] == panel and r["set"] == "extended")
        require(
            old["denominators"] == d and old["columns"] == record["columns"][: len(old["names"])],
            "Earlier controls changed",
        )
        (mix,) = weights
        reads = float(witness.high / (d[0] * SCALE))
        limits.append(
            dict(
                panel=panel,
                choices=len(EXPANDED),
                active=len(mix),
                reads=reads,
                **{
                    k: float(-x / (SCALE * z))
                    for k, x, z in zip(QUALITY, witness.losses, d, strict=True)
                },
            )
        )
        shares.extend(
            dict(panel=panel, method=EXPANDED[i], share=float(v)) for i, v in sorted(mix.items())
        )
    return dict(limits=limits, shares=shares)


def overview(articles, logs, counts, previous):
    expected = {(p, k) for p in PANELS for k in ORDER}
    table = {(r["panel"], r["method"]): r for r in logs}
    hist = {(r["panel"], r["method"]): r for r in counts}
    old = {(r["panel"], r["method"]): r for r in previous}
    require(
        len(logs) == len(counts) == len(expected) and set(table) == set(hist) == expected,
        "Missing work ledger",
    )
    for section, panels in COLLECTIONS.items():
        n = sum(PANELS[k] for k in panels)
        for key in ORDER:
            parts = [p for p in articles[key] if p["panel"] in panels]
            freq = [sum(int(hist[p, key]["buy" + str(i)]) for p in panels) for i in range(9)]
            work = {
                k: sum(int(table[p, key][k]) for p in panels)
                for k in (
                    "n",
                    "reads",
                    "paid",
                    "first_two",
                    "third",
                    "tokens",
                    "old_unread",
                    "old_paid",
                    "new",
                )
            }
            require(
                n == work["n"] == sum(t["n"] for t in parts) == sum(freq)
                and work["paid"] == sum(freq[1:])
                and work["first_two"] == sum(freq[2:])
                and work["third"] == sum(freq[3:])
                and sum(t["reads"] for t in parts)
                == work["reads"]
                == sum(i * c for i, c in enumerate(freq))
                and work["tokens"] == sum(t["tokens"] for t in parts)
                and work["old_unread"] + work["old_paid"] + work["new"] == n,
                "Unreconciled service",
            )
            if key not in NEW:
                require(work["old_unread"] == freq[0] and work["old_paid"] == 0, "Wrong terminal")
            if key in MATCH[-4:]:
                require(
                    all(table[p, key]["order_sha"] == table[p, SAME]["order_sha"] for p in panels),
                    "Bonus changed acquisitions",
                )
            stats = summary(parts)
            if key in KNOWN:
                require(
                    all(abs(stats[k] - float(old[section, key][k])) < 1e-11 for k in METRICS),
                    "Changed earlier controls",
                )
            yield dict(
                panel=section,
                method=key,
                n=n,
                late_n=int(sum(t["n_late"] for t in parts)),
                hard_n=int(sum(t["n_hard"] for t in parts)),
                **stats,
                **{f"buy{j}": v for j, v in enumerate(freq)},
            )


def expanded(local, panels, replicates):
    weights = draws([sum(r["panel"] == p for r in local[SAME]) for p in panels], replicates)
    fixed = {k: transforms(local[k], weights, ("f1",))["f1"] for k in EXPANDED}
    varied = {k: transforms(local[k], weights, ("f1", "reads")) for k in ORDER if k not in EXPANDED}
    for group in ("extended", "all"):
        options = [[k for k in SETS[group] if int(k[-1]) == depth] for depth in range(9)]
        winners = [max(pool, key=lambda k: fixed[k][0]) for pool in options]
        scores = np.column_stack([np.maximum.reduce([fixed[k] for k in pool]) for pool in options])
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
            dict(panel=section, **r) for r in expanded(local, panels, replicates)
        )
    return dict(output)
