"""Independent accounting and article-grouped comparisons for physical service."""

from collections import Counter

import numpy as np

from .beacon import require
from .beacon_field import POWERS
from .beacon_record import PANELS
from .beacon_stats import draws, interval, transforms
from .queue_budget import AGAIN, ALL, SCHEDULES, order
from .trail import history, verify_trace

CLOCKS = (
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
    "total",
    *CLOCKS,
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
)
QUALITY = ("f1", "source", "late", "hard")
GRADES = ("exact", *QUALITY, "supported", "identical", "reads", "cost")
TAGS = (*GRADES, "buy0", "buy1", "buy2", "buy3", "buy4", "buy5", "buy6", "buy7", "buy8")


def close(a, b):
    return abs(a - b) <= 1e-8 * max(1, abs(b))


def validate_steps(name, bill, waves):
    need = int(bill["n"])
    rows = int(bill["calls"])
    require(
        int(bill["waves"]) == len(waves)
        and rows >= 0
        and 0 < int(bill["agreed"]) <= rows <= 8 * need,
        "Wrong charges",
    )
    for step, record in enumerate(waves, 1):
        m = int(record["count"])
        require(
            int(record["step"]) == step
            and 0 < m <= rows
            and (name in ("eight", "mixture", "earlier") or m <= need)
            and int(record["batches"]) == (m + 31) // 32
            and m <= int(record["tokens"]) <= int(record["padded"]) <= 384 * m
            and int(record["padded"]) % 8 == 0,
            "Bad wave",
        )
    for k in ("count", "tokens", "padded", "batches"):
        require(
            sum(int(r[k]) for r in waves) == int(bill["calls" if k == "count" else k]),
            "Missing expense",
        )
    if name in SCHEDULES:
        repairs = int(bill["repairs"])
        direct = len(waves) - repairs
        require(
            int(bill["proposals"]) == int(bill["agreed"]) == need
            and 0 <= repairs <= 7
            and sum(int(w["count"]) for w in waves[:direct]) == need
            and (name == "queue" or repairs == 0)
            and (repairs == 0) == (rows == need),
            "Inconsistent repair",
        )
        if name == "queue":
            for w in waves[:direct]:
                require(int(w["count"]) == (2 * need + 4) // 5, "Unexpected geometric order")
                need -= int(w["count"])
    else:
        require(
            int(bill["repairs"]) == 0
            and rows == int(bill["agreed"])
            and 0 <= int(bill["proposals"]) <= (need if name == "selective" else 0),
            "Unexpected proposal or repair",
        )
        if name in ("eight", "one", "mixture"):
            require(
                len(waves) == 1
                and (
                    2 * need <= rows <= 3 * need
                    if name == "mixture"
                    else rows == (8 if name == "eight" else 1) * need
                ),
                "Wrong fixed policy",
            )
    require(
        int(bill["proposals"])
        <= int(bill["proposed_tokens"])
        <= int(bill["proposal_pad"])
        <= 384 * int(bill["proposals"])
        and float(bill["infer"]) + float(bill["decode"]) <= float(bill["proposal"]) + 1e-8,
        "Extra proposal work",
    )


def check(job, indices, services, waves, n, solver):
    schedule = order(job)
    by = {row["category"]: row for row in indices}
    require(
        len(indices) == 3
        and set(by) == {"single", "field", "direct"}
        and len({(a["docs"], a["tokens"], a["load"]) for a in indices}) == 1
        and all(
            a["panel"] == job
            and a["solver"] == solver
            and min(
                float(a[k])
                for k in ("docs", "tokens", "index_bytes", "setup", "load", "build", "reopen")
            )
            > 0
            and close(float(a["build"]) + float(a["reopen"]), float(a["setup"]))
            for a in indices
        ),
        "Inconsistent preparation",
    )
    require(
        len(services) == len(schedule)
        and len({(x["ids_sha"], x["question_sha"], x["prompt_sha"]) for x in services}) == 1
        and len({x["order_sha"] for x in services if x["method"] != "eight"}) == 1,
        "Missing or inconsistent reader",
    )
    seen = Counter()
    for slot, (name, row) in enumerate(zip(schedule, services, strict=True), 1):
        seen[name] += 1
        cat = "single" if name == "earlier" else "direct" if name == "eight" else "field"
        m = {k: float(row[k]) for k in WORK}
        require(
            row["panel"] == job
            and row["method"] == name
            and int(row["slot"]) == slot
            and row["category"] == cat
            and int(row["rep"]) == seen[name]
            and int(row["n"]) == n
            and all(0 <= v < np.inf for v in m.values())
            and float(row["warmup"]) > 0
            and close(m["setup"], float(by[cat]["setup"]))
            and close(m["elapsed"], sum(m[k] for k in CLOCKS))
            and close(m["total"], m["setup"] + m["elapsed"]),
            "Missing service cost",
        )
        rows = [r for r in waves if int(r["slot"]) == slot]
        require(
            all(
                r["panel"] == job and r["method"] == name and int(r["rep"]) == seen[name]
                for r in rows
            ),
            "Wrong panel owner",
        )
        validate_steps(name, row, rows)
    require(sum(int(r["waves"]) for r in services) == len(waves), "Unassigned charge")


def readset(trace):
    h = history(trace)
    mask = np.bitwise_or.reduce(np.where(h >= 0, POWERS[np.maximum(h, 0)], 0), axis=1).astype("u1")
    verify_trace(trace, mask)
    return (mask[:, None] & POWERS) > 0


def verify(name, v, bill):
    ids, loc, t, code = v["ids"], v["order"], v["response"], v["code"]
    n = len(ids)
    i = np.arange(n)
    require(
        n == int(bill["n"])
        and ids.shape == loc.shape == (n, 8)
        and ids.min() >= 0
        and np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0)
        and (np.all(loc == -1) if name == "eight" else np.all(np.sort(loc, axis=1) == np.arange(8)))
        and t.shape == (n, 6)
        and code.shape == (n,)
        and np.all((0 <= code) & (code < 16))
        and np.array_equal(t[:, 5], code // 2)
        and np.array_equal(t[:, 0], ids[i, code // 2])
        and np.all((t[:, 1] >= 0) & (t[:, 1] < t[:, 2]))
        and t[:, 3].sum() == int(bill["calls"])
        and t[:, 4].sum() == int(bill["tokens"])
        and np.array_equal((history(v["trace"]) >= 0).sum(1), t[:, 3]),
        "Bad delivery",
    )
    if name == "earlier":
        require(
            np.array_equal(v["trace"], v["allowed"])
            and v["width"].shape == (n,)
            and np.all((0 <= v["width"]) & (v["width"] <= 4))
            and np.all((v["width"] == 0) | (history(v["trace"])[:, 0] == loc[:, 0]))
            and t[:, 4].sum() <= 320 * n,
            "Wrong previous policy",
        )
        return
    permit = readset(v["allowed"])
    actual = readset(v["trace"])
    p = v["paid"]
    require(
        permit.sum() == int(bill["agreed"])
        and np.all(~permit | actual)
        and p.shape == (n, 8, 7)
        and np.isfinite(p[actual]).all()
        and np.isnan(p[~actual]).all()
        and np.array_equal(np.where(actual, p[:, :, 6], 0).sum(1), t[:, 4]),
        "Unpaid or misbilled",
    )
    if name not in SCHEDULES or int(bill["repairs"]) == 0:
        require(np.array_equal(v["trace"], v["allowed"]), "Unauthorized additional read")
    j = code // 2
    paid = code % 2 == 1
    require(
        permit[i[paid], j[paid]].all()
        and np.array_equal(t[paid, 1:3], p[i[paid], j[paid], :2])
        and np.all(paid == (permit.sum(1) > 0)),
        "Different selected purchase",
    )
    stop = v["stop"]
    q = stop >= 0
    quote = v["quoted"]
    require(
        stop.shape == (n,)
        and np.all((stop >= -1) & (stop < 8))
        and q.sum() == int(bill["proposals"])
        and quote.shape == (n, 6)
        and np.isfinite(quote).all()
        and (quote[q, 0] < quote[q, 1]).all()
        and (quote[~q] == 0).all(),
        "Missing proposal",
    )
    if name in SCHEDULES or name == "selective":
        require(np.array_equal(stop[~paid], j[~paid]), "Unavailable proposal")
    if name == "one":
        require((t[:, 3] == 1).all(), "Different fixed count")
    if name == "mixture":
        require(np.isin(t[:, 3], (2, 3)).all(), "Improper mixture")


def paired(a, b):
    def count(k, axis=None):
        d = a[k] != b[k]
        return int((d.any(axis) if axis else d).sum())

    pay = 0
    coords = 0
    logits = 0
    metrics = 0
    if "paid" in a and "paid" in b:
        x = a["paid"]
        y = b["paid"]
        shared = np.isfinite(x[:, :, 0]) & np.isfinite(y[:, :, 0])
        pay = int(shared.sum())
        coords = int((x[shared, :2] != y[shared, :2]).any(1).sum())
        logits = int((x[shared, 2:5] != y[shared, 2:5]).any(1).sum())
        metrics = count("quoted", 1)
    t, u = a["response"], b["response"]
    return dict(
        n=len(t),
        trace=count("trace"),
        allowed=count("allowed"),
        code=count("code"),
        quote=count("stop"),
        proposals=metrics,
        reads=int((t[:, 3] != u[:, 3]).sum()),
        tokens=int((t[:, 4] != u[:, 4]).sum()),
        passage=int((t[:, 0] != u[:, 0]).sum()),
        output=int((t[:, :3] != u[:, :3]).any(1).sum()),
        shared=pay,
        changed_raw=logits,
        changed_span=coords,
    )


def articles(cluster, t, oracle, ref, em, f1, gold_mask, order):
    source = t[:, 0] == ref
    same = (t[:, :3] == oracle[:, :3]).all(1)
    late = gold_mask[:, 3:].any(1)
    hard = np.take_along_axis(gold_mask, order, axis=1)[:, 3:].any(1)
    rows = []
    for pos, k in enumerate(np.unique(cluster)):
        keep = cluster == k
        a = keep & late
        b = keep & hard
        rows.append(
            dict(
                article=pos,
                n=int(keep.sum()),
                n_late=int(a.sum()),
                n_hard=int(b.sum()),
                exact=int(em[keep].sum()),
                f1=float(f1[keep].sum()),
                source=int(source[keep].sum()),
                late=float(f1[a].sum()),
                hard=float(f1[b].sum()),
                supported=float(f1[keep & source].sum()),
                identical=int(same[keep].sum()),
                reads=int(t[keep, 3].sum()),
                cost=int(t[keep, 4].sum()),
                **{f"buy{j}": int((t[keep, 3] == j).sum()) for j in range(9)},
            )
        )
    require(sum(row["n"] for row in rows) == len(ref), "Bad population")
    return rows


def observations(rows, services):
    """Use one repetition-average contribution per article. Preserve each individual receipt."""
    by = {}
    for s in services:
        key = (s["panel"], s["method"], int(s["rep"]))
        require(key not in by, "Duplicate timed delivery")
        by[key] = s
    data = {h: [] for h in by}
    for r in rows:
        key = (r["panel"], r["method"], int(r["rep"]))
        data[key].append({k: float(v) for k, v in r.items() if k not in ("panel", "method")})
    for key, group in data.items():
        s = by[key]
        require(
            [v["article"] for v in group] == list(range(len(group)))
            and sum(v["n"] for v in group) == int(s["n"])
            and sum(v["reads"] for v in group) == int(s["calls"])
            and sum(v["cost"] for v in group) == int(s["tokens"]),
            "Per-article work changed",
        )
        for r in group:
            require(
                0 < r["n"]
                and all(
                    0 <= r[k] <= r["n"]
                    for k in ("source", "exact", "identical", "n_late", "n_hard")
                )
                and 0 <= r["supported"] <= r["f1"] + 1e-10 <= r["n"] + 1e-9
                and all(0 <= r[k] <= r["n_" + k] + 1e-9 for k in ("late", "hard"))
                and sum(r[f"buy{j}"] for j in range(9)) == r["n"]
                and sum(j * r[f"buy{j}"] for j in range(9)) == r["reads"],
                "Invalid counts",
            )
    groups = {}
    time = {}
    for panel in dict.fromkeys(row["panel"] for row in services):
        common = None
        for method in ALL:
            a = (panel, method)
            reps = [(*a, h) for h in range(1, 2 + int(method in AGAIN))]
            batch = [by[h] for h in reps]
            time[a] = {k: float(np.mean([float(r[k]) for r in batch])) for k in WORK}
            time[a].update(
                fast=min(float(r["total"]) for r in batch),
                slow=max(float(r["total"]) for r in batch),
            )
            shared = [
                [(r["article"], r["n"], r["n_late"], r["n_hard"]) for r in data[h]] for h in reps
            ]
            if common is None:
                common = shared[0]
            require(all(x == common for x in shared), "Article pairing changed")
            groups[a] = [
                {k: sum(r[k] for r in part) / len(reps) for k in ("n", "n_hard", "n_late", *TAGS)}
                for part in zip(*(data[h] for h in reps), strict=True)
            ]
    return groups, time


def ceiling(method, own, speed_goal):
    """All components outside the named change stay at their measured values."""
    other = own["total"] - own[method]
    available = speed_goal - other
    return dict(
        block=method,
        component=own[method],
        unchanged=other,
        left=available,
        feasible=int(available > 0),
        necessary=own[method] / available if available > 0 else -1,
    )


def report(articles, services, panels=PANELS, draw_count=10000):
    groups, timing = observations(articles, services)
    result = {k: [] for k in ("summary", "intervals", "choice", "limit", "contrast")}
    others = tuple(k for k in ALL if k not in SCHEDULES)
    for panel in (*panels, "pooled"):
        blocks = panels if panel == "pooled" else (panel,)
        weights = draws([len(groups[p, "eight"]) for p in blocks], n=draw_count)
        values = {}
        times = {}
        n = sum(r["n"] for p in blocks for r in groups[p, "eight"])
        for method in ALL:
            totals = [r for p in blocks for r in groups[p, method]]
            values[method] = transforms(totals, weights, GRADES)
            times[method] = {
                k: sum(timing[p, method][k] for p in blocks) for k in timing[blocks[0], method]
            }
        rows = {}
        for method in ALL:
            v = values[method]
            w = times[method]
            require(
                close(v["reads"][0] * n, w["calls"]) and close(v["cost"][0] * n, w["tokens"]),
                "Average work mismatch",
            )
            delta = {k: v[k] - values["eight"][k] for k in QUALITY}
            worst = min(a[0] for a in delta.values())
            lower = min(float(np.quantile(a[1:], 0.025)) for a in delta.values())
            part = [r for p in blocks for r in groups[p, method]]
            rows[method] = dict(
                panel=panel,
                method=method,
                n=int(n),
                late_n=int(sum(r["n_late"] for r in part)),
                hard_n=int(sum(r["n_hard"] for r in part)),
                **{k: v[k][0] for k in GRADES},
                **{k + "_delta": vec[0] for k, vec in delta.items()},
                worst=worst,
                lower=lower,
                passed=int(worst >= -0.01),
                strict=int(worst >= 0),
                protected=int(lower >= -0.01),
                **w,
                ms=1000 * w["total"] / n,
                relative=times["eight"]["total"] / w["total"],
                against_queue=w["total"] / times["queue"]["total"],
                **{f"buy{j}": sum(r[f"buy{j}"] for r in part) for j in range(9)},
            )
            result["summary"].append(rows[method])
            for k, vec in {**v, **{k + "_delta": b for k, b in delta.items()}}.items():
                result["intervals"].append(
                    dict(panel=panel, method=method, measure=k, **interval(vec))
                )
            for k in GRADES:
                result["contrast"].append(
                    dict(
                        panel=panel, other=method, measure=k, **interval(values["queue"][k] - v[k])
                    )
                )
        main = rows["queue"]
        for rule in ("any", "passed", "strict", "protected"):
            candidates = [k for k in others if rule == "any" or rows[k][rule]]
            best = min(candidates, key=lambda s: rows[s]["total"])
            rival = rows[best]
            gate = main["passed" if rule == "any" else rule]
            speed = rival["total"] / main["total"]
            result["choice"].append(
                dict(
                    panel=panel,
                    criterion=rule,
                    competitor=best,
                    eligible=len(candidates),
                    qualified=gate,
                    quality=main["worst"],
                    other_quality=rival["worst"],
                    seconds=main["total"],
                    other_seconds=rival["total"],
                    speed=speed,
                    lower=rival["fast"] / main["slow"],
                    upper=rival["slow"] / main["fast"],
                    gap=main["total"] - rival["total"] / 2,
                    success=int(rule != "any" and gate and speed >= 2),
                )
            )
            if rule == "passed":
                blocks_of_work = {
                    **main,
                    "all_except_reading": main["total"] - main["reading"],
                    "answer_models": main["proposal"] + main["reading"],
                    "all_queries": main["elapsed"],
                    "routing": main["neighborhood"]
                    + main["prediction"]
                    + main["decisions"]
                    + main["projection"],
                }
                for k in (
                    "setup",
                    *CLOCKS,
                    "all_except_reading",
                    "answer_models",
                    "all_queries",
                    "routing",
                ):
                    result["limit"].append(
                        dict(
                            panel=panel,
                            competitor=best,
                            target=rival["total"] / 2,
                            **ceiling(k, blocks_of_work, rival["total"] / 2),
                        )
                    )
    return result
