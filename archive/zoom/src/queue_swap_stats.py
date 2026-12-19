"""Verify aggregate charges and compare actual delivery policies on paired articles.

Only NumPy and the frozen queue definitions are needed for the public replay.
"""

from collections import Counter

import numpy as np

from .queue_swap import (
    ARMS,
    CORE,
    DIRECT,
    GAPS,
    PANELS,
    REFERENCE,
    REPS,
    check,
    order,
    recipe,
)

STAGES = (
    "retrieval",
    "locator",
    "projection",
    "neighborhood",
    "prediction",
    "proposal",
    "reading",
    "decisions",
    "format",
)
WORK = (
    "setup",
    "elapsed",
    "outer",
    "total",
    *STAGES,
    "infer",
    "decode",
    "calls",
    "tokens",
    "padded",
    "batches",
    "waves",
    "agreed",
    "repairs",
    "proposals",
    "proposed_tokens",
    "proposal_pad",
    "warmup",
)
COUNTS = ("n", "n_late", "n_hard")
GRADES = ("exact", "f1", "source", "late", "hard", "supported", "identical", "reads", "cost")
BINS = tuple(f"buy{j}" for j in range(9))
TAGS = COUNTS + GRADES + BINS
WEIGHTS = {"late": "n_late", "hard": "n_hard"}
MEASURES = ("f1", "source", "late", "hard")
SAFETY = {"answers": MEASURES[:2], "hard_cases": MEASURES}
MENUS = {
    "direct": DIRECT,
    "all": tuple(k for k in ARMS if k != CORE),
    "distinct": tuple(k for k in ARMS if k not in (CORE, "bound", "length")),
}
BASE = ARMS.index(REFERENCE)
PRIMARY = ARMS.index(CORE)
# Same number of draws and seed as the historical article analysis.
DRAWS = 10000
SEED = 271643


def close(x, y):
    return abs(float(x) - float(y)) <= 1e-8 * max(1.0, abs(float(y)))


def clocks(job, rep, indices, bills, waves):
    """Check all independent clocks, index costs and batches on both live and public data."""
    n = 48 if job == "pilot" else 10000
    by = {a["category"]: a for a in indices}
    check(len(indices) == 3 and set(by) == {"single", "direct", "field"})
    check(len({(a["docs"], a["tokens"], a["load"]) for a in indices}) == 1)
    for a in indices:
        check(a["panel"] == job and int(a["rep"]) == rep and a["solver"] == "metal")
        check(
            all(
                0 < float(a[k]) < np.inf
                for k in (
                    "docs",
                    "tokens",
                    "load",
                    "setup",
                    "outer_setup",
                    "index_bytes",
                    "build",
                    "reopen",
                )
            )
        )
        check(
            close(float(a["build"]) + float(a["reopen"]), a["setup"])
            and float(a["setup"]) <= float(a["outer_setup"])
        )
    check(tuple(b["method"] for b in bills) == order(job, rep))
    for k in ("ids_sha", "question_sha", "prompt_sha"):
        check(len({a[k] for a in bills}) == 1, k)
    check(len({a["order_sha"] for a in bills if recipe(a["method"]).service != "eight"}) == 1)
    check(sum(int(b["waves"]) for b in bills) == len(waves))
    ans = {}
    for pos, b in enumerate(bills, 1):
        name = b["method"]
        plan = recipe(name)
        index = by[plan.category]
        check(
            b["panel"] == job
            and int(b["rep"]) == rep
            and int(b["slot"]) == pos
            and int(b["n"]) == n
        )
        check(b["category"] == plan.category and int(b["peak"]) > 0)
        check(int(b["spatial_queries"]) == n * (plan.spatial != "field"))
        check(
            int(b["passage_solves_replaced"])
            == n * (plan.proposal in ("exchange_zero", "exchange_step"))
        )
        c = {k: float(b[k]) for k in WORK}
        check(all(0 <= v < np.inf for v in c.values()))
        check(close(index["outer_setup"], c["setup"]) and c["warmup"] > 0)
        check(close(c["elapsed"], sum(c[k] for k in STAGES)) and 0 < c["elapsed"] <= c["outer"])
        check(close(c["outer"] + c["setup"], c["total"]))
        check(0 < c["agreed"] <= c["calls"] <= 8 * n)
        check(
            0 <= c["proposals"] <= c["proposed_tokens"] <= c["proposal_pad"] <= 384 * c["proposals"]
        )
        check(c["infer"] + c["decode"] <= c["proposal"] + 1e-8)
        f = [t for t in waves if int(t["slot"]) == pos]
        check(len(f) == c["waves"] > 0)
        for j, t in enumerate(f, 1):
            m = int(t["count"])
            check(
                t["method"] == name
                and int(t["rep"]) == rep
                and t["panel"] == job
                and int(t["step"]) == j
                and 0 < m <= c["calls"]
            )
            check(
                m <= int(t["tokens"]) <= int(t["padded"]) <= 384 * m and int(t["padded"]) % 8 == 0
            )
            check(int(t["batches"]) == (m + 31) // 32)
        for k in ("count", "tokens", "padded", "batches"):
            check(sum(int(t[k]) for t in f) == c["calls" if k == "count" else k])
        if name in GAPS:
            check(
                n <= c["calls"] <= 7 * n
                and len(f) == 1
                and c["agreed"] == c["calls"]
                and c["proposals"] == c["repairs"] == 0
            )
        if name == REFERENCE:
            check(c["calls"] == n * 8 and len(f) == 1)
        if plan.service == "one":
            check(c["calls"] == n and c["proposals"] == 0)
        if plan.service in ("queue", "length", "bound"):
            check(
                c["agreed"] == n
                and c["proposals"] == n
                and (c["repairs"] == 0) == (c["calls"] == n)
            )
        c.update(
            validation=c["outer"] - c["elapsed"],
            build=float(index["build"]),
            reopen=float(index["reopen"]),
            setup_check=c["setup"] - float(index["setup"]),
            index_bytes=float(index["index_bytes"]),
            load=float(index["load"]),
            peak=int(b["peak"]),
        )
        check(
            close(
                c["total"],
                sum(c[k] for k in (*STAGES, "validation", "build", "reopen", "setup_check")),
            )
        )
        ans[name] = c
    return ans


def charge_tables(tables):
    out = {}
    for j in PANELS:
        for rep in REPS:
            idx, bill, wave = (
                [a for a in tables[k] if a["panel"] == j and int(a["rep"]) == rep]
                for k in ("indices", "services", "waves")
            )
            out[j, rep] = clocks(j, rep, idx, bill, wave)
    for t in tables.values():
        check(all((r["panel"], int(r["rep"])) in out for r in t))
    return out


def validate(job, data, times):
    check(
        data.ndim == 4 and data.shape[:2] == (len(REPS), len(ARMS)) and data.shape[3] == len(TAGS)
    )
    check(data.shape[2] > 0 and np.isfinite(data).all() and (data >= 0).all())
    cols = dict(zip(TAGS, np.moveaxis(data, -1, 0), strict=True))
    for k in COUNTS:
        check((cols[k] == cols[k][0, 0]).all() and cols[k].sum() > 0, k)
    num = cols["n"]
    check((num > 0).all() and (num.sum(axis=2) == 10000).all())
    for k in ("source", "exact", "identical", "n_late", "n_hard", "f1"):
        check((cols[k] <= num + 1e-7).all())
    for k in ("late", "hard"):
        check((cols[k] <= cols["n_" + k] + 1e-7).all())
    check((cols["supported"] <= cols["f1"] + 1e-7).all())
    # Under the historical normalizer two empty token lists have EM=1, F1=0.
    for k in (*COUNTS, "exact", "identical", "source", "reads", "cost", *BINS):
        check((cols[k] == np.floor(cols[k])).all())
    check((sum(cols[k] for k in BINS) == num).all())
    check((sum(i * cols[k] for i, k in enumerate(BINS)) == cols["reads"]).all())
    check((cols["buy8"][:, BASE] == num[:, BASE]).all())
    check((cols["identical"][:, BASE] == num[:, BASE]).all())
    for i, rep in enumerate(REPS):
        for j, arm in enumerate(ARMS):
            f = times[job, rep][arm]
            check(
                cols["reads"][i, j].sum() == f["calls"] and cols["cost"][i, j].sum() == f["tokens"]
            )
            if arm in GAPS:
                check(cols["buy0"][i, j].sum() == cols["buy8"][i, j].sum() == 0)


def resample(blocks, n=DRAWS):
    rng = np.random.default_rng(SEED)
    parts = []
    for m in blocks:
        check(m > 0)
        ids = rng.integers(0, m, size=(n, m))
        w = np.zeros((n + 1, m), float)
        w[0] = 1.0
        np.add.at(w, (np.arange(1, n + 1)[:, None], ids), 1)
        parts.append(w)
    return np.column_stack(parts)


def ratios(data, draws):
    # Every arm and both repeats get the same draw of entire articles.
    check(data.ndim == 3 and len(data) == len(ARMS) and data.shape[1] == draws.shape[1])
    v = draws @ data.transpose(1, 0, 2).reshape(len(draws.T), -1)
    v = v.reshape(len(draws), len(ARMS), len(TAGS))
    x = {k: v[:, :, i] for i, k in enumerate(TAGS)}
    for k in COUNTS:
        check((x[k] > 0).all() and np.array_equal(x[k], np.repeat(x[k][:, :1], len(ARMS), axis=1)))
    return {k: x[k] / x[WEIGHTS.get(k, "n")] for k in GRADES}


def interval(values):
    check(values.ndim == 1 and len(values) > 1 and np.isfinite(values).all())
    v = np.percentile(values[1:], [2.5, 97.5])
    return dict(observed=values[0], lo=v[0], hi=v[1])


def select(eligible, seconds, allowed):
    keep = np.zeros(len(ARMS), bool)
    keep[[ARMS.index(k) for k in allowed]] = True
    check(keep[BASE] and not keep[PRIMARY] and (seconds > 0).all() and eligible[:, BASE].all())
    active = eligible & keep
    winner = np.argmin(np.where(active, seconds, np.inf), axis=1)
    check(active[np.arange(len(active)), winner].all())
    return winner, active.sum(1)


def prices(times, panels, rep):
    out = []
    for arm in ARMS:
        blocks = [[times[p, i][arm] for p in panels] for i in (REPS if rep == 0 else (rep,))]
        row = {}
        for k in blocks[0][0]:

            def combine(q, k=k):
                return max(z[k] for z in q) if k == "peak" else sum(z[k] for z in q)

            v = [combine(d) for d in blocks]
            row[k] = max(v) if k == "peak" else sum(v) / len(v)
        row["original_clock"] = row["build"] + row["reopen"] + row["elapsed"]
        row["all_warm_operations"] = row["total"] + row["warmup"] + row["load"]
        check(close(row["total"], row["original_clock"] + row["validation"] + row["setup_check"]))
        out.append(row)
    return out


def compare(scores, costs, tag, out):
    seconds = np.array([v["total"] for v in costs])
    n = len(scores["f1"])
    idx = np.arange(n)
    work = costs[PRIMARY]
    # The following ceiling leaves all observed search and full reader work fixed.
    retain = work["retrieval"] + work["reading"] + work["format"]
    for safety, metrics in SAFETY.items():
        worst = np.minimum.reduce([scores[k] - scores[k][:, [BASE]] for k in metrics])
        check(worst.shape == (n, len(ARMS)))
        for tolerance in (0, 1):
            eligible = worst >= -tolerance / 100
            passed = eligible[:, PRIMARY]
            for menu, allowed in MENUS.items():
                ref, count = select(eligible, seconds, allowed)
                common = dict(**tag, quality=safety, tolerance=tolerance, menu=menu)
                fastest = int(ref[0])
                speed = seconds[ref] / seconds[PRIMARY]
                check((speed > 0).all() and (speed <= seconds[BASE] / seconds[PRIMARY]).all())
                good = (speed >= 2) & passed
                # These draw frequencies hold all service prices fixed.
                out["choice"].append(
                    dict(
                        **common,
                        eligible=int(count[0]),
                        queue_pass=int(passed[0]),
                        competitor=ARMS[fastest],
                        queue_margin=100 * worst[0, PRIMARY],
                        other_margin=100 * worst[0, fastest],
                        queue_s=seconds[PRIMARY],
                        other_s=seconds[fastest],
                        speed=speed[0],
                        lo=interval(speed)["lo"],
                        hi=interval(speed)["hi"],
                        gap_s=seconds[PRIMARY] - seconds[fastest] / 2,
                        success=int(good[0]),
                        draws=n - 1,
                        qualified_draws=int(passed[1:].sum()),
                        twofold_draws=int(good[1:].sum()),
                        keep_read_search_format_s=retain,
                        if_only_read_search_format=seconds[fastest] / retain,
                        if_free_solver_and_entire_proposal=seconds[fastest]
                        / (work["total"] - work["proposal"]),
                        original_clock_ratio=costs[fastest]["original_clock"]
                        / work["original_clock"],
                        with_shared_preparation=costs[fastest]["all_warm_operations"]
                        / work["all_warm_operations"],
                    )
                )
                counts = Counter(ref[1:])
                check(sum(counts.values()) == n - 1)
                for pos, value in sorted(counts.items()):
                    out["winners"].append(
                        dict(**common, method=ARMS[pos], times=value, draws=n - 1)
                    )
                for k, v in scores.items():
                    delta = v[:, PRIMARY] - v[idx, ref]
                    scale = 1 if k in ("reads", "cost") else 100
                    out["conditional"].append(
                        dict(**common, metric=k, multiplier=scale, **interval(delta * scale))
                    )


def record(scores, data, costs, tag, out):
    for i, method in enumerate(ARMS):
        q = {k: v[0, i] for k, v in scores.items()}
        agg = dict(zip(TAGS, data[i].sum(axis=0), strict=True))
        bill = costs[i]
        check(
            close(q["reads"] * agg["n"], bill["calls"])
            and close(q["cost"] * agg["n"], bill["tokens"])
        )
        differences = {k: 100 * (scores[k][0, i] - scores[k][0, BASE]) for k in MEASURES}
        gate = {}
        for label, keys in SAFETY.items():
            w = min(differences[k] for k in keys)
            gate.update(
                {label + "_min_pp": w, label + "_strict": int(w >= 0), label + "_one": int(w >= -1)}
            )
        row = dict(
            **tag,
            method=method,
            category=recipe(method).category,
            direct=int(method in DIRECT),
            **{k: agg[k] for k in COUNTS},
            **q,
            **{k + "_delta_pp": v for k, v in differences.items()},
            **gate,
            **bill,
            **{k: agg[k] for k in BINS},
            ms=1000 * bill["total"] / agg["n"],
            eight_over_method=costs[BASE]["total"] / bill["total"],
            method_over_queue=bill["total"] / costs[PRIMARY]["total"],
        )
        out["summary"].append(row)
        for k, v in scores.items():
            scale = 1 if k in ("reads", "cost") else 100
            for contrast, x in (
                ("level", v[:, i]),
                ("minus_eight", v[:, i] - v[:, BASE]),
                ("queue_minus_method", v[:, PRIMARY] - v[:, i]),
            ):
                out["effects"].append(
                    dict(
                        **tag,
                        method=method,
                        metric=k,
                        contrast=contrast,
                        multiplier=scale,
                        **interval(scale * x),
                    )
                )
    compare(scores, costs, tag, out)


def report(tables, arrays, draws=DRAWS):
    cost = charge_tables(tables)
    check(set(arrays) == set(PANELS))
    for job, x in arrays.items():
        validate(job, x, cost)
    out = {k: [] for k in ("summary", "effects", "choice", "conditional", "winners")}
    for job in (*PANELS, "pooled"):
        panels = PANELS if job == "pooled" else (job,)
        d = np.concatenate([arrays[j] for j in panels], axis=2)
        w = resample([arrays[j].shape[2] for j in panels], draws)
        for rep in (0, *REPS):
            values = d.mean(axis=0) if rep == 0 else d[rep - 1]
            price = prices(cost, panels, rep)
            grade = ratios(values, w)
            tag = dict(panel=job, repeat=rep)
            record(grade, values, price, tag, out)
    return out
