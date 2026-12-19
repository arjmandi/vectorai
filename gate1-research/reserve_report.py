"""Report the fixed rate intervention on seen data without changing any prior result."""

import json

import numpy as np
from reserve_run import DEST, PACKETS
from window_data import ROOT
from window_report import RIVALS, SELECTED, TASK, diff, ratio, resolve
from window_score import CAP, STORE, TOTAL
from window_wire import METHODS

from common import save_csv, save_json, verify
from grade import weights


def summarize(samples, name, draws, new):
    a = {}
    rows = []
    for v in ("original", "edited"):
        versions = [x[v] for x in samples]
        vals = [obj["results"][name] if new else resolve(obj, name) for obj in versions]

        def col(key, vals=vals):
            return np.array([r[key] for r in vals])

        a[v + "_rrse"] = ratio(draws, col("sse"), col("energy"), True)
        a[v + "_centered"] = ratio(draws, col("sse"), col("center"), True)
        a[v + "_wording"] = ratio(draws, col("clauses"), col("rows"))
        a[v + "_facts"] = ratio(draws, col("facts"), col("rows"))
        result = dict(
            version=v,
            method=name if new else "old_" + name,
            rrse=a[v + "_rrse"][0],
            centered=a[v + "_centered"][0],
            **{
                k: int(col(k).sum())
                for k in ("rows", "facts", "clauses", "denials", "retained", "inserted")
            },
        )
        if v == "original":
            counts = col("bench")
            key = "verified"
            per = 320
        else:
            label = "fixed" if new or name not in METHODS else "chosen"
            edits = [r[label] for r in vals]
            counts = np.array([r["pairs"] for r in edits])
            key = "both"
            per = 64
            a["neighbor"] = ratio(
                draws,
                [r["neighbor"]["sse"] for r in edits],
                [r["neighbor"]["energy"] for r in edits],
                True,
            )
        a[key] = 100 * (draws @ counts[:, :, 1].sum(1)) / (3 * per * TOTAL)
        result["questions_or_pairs"] = 3 * per * TOTAL
        result["verified"] = int(counts[:, :, 1].sum())
        result["answers"] = int(counts[:, :, 0].sum())
        for j, t in enumerate(TASK):
            a[key + "_" + t] = 100 * (draws @ counts[:, j, 1]) / (per * TOTAL)
            result[t] = int(counts[:, j, 1].sum())
        if new and name != "reference":
            result.update(
                fit_s=np.mean([r["cost"]["fit_s"] for r in versions]),
                read_s=col("read_s").mean(),
                solve_s=col("solve_s").mean(),
                reader_peak=col("reader_peak").max(),
                writer_peak=col("writer_peak").max(),
            )
        else:
            result.update(fit_s="", read_s="", solve_s="", reader_peak="", writer_peak="")
        rows.append(result)
    return a, rows


def check(new):
    rows = []
    for i, doc in enumerate(new):
        for v, entry in doc.items():
            c = entry["cost"]
            assert (
                c["header"]
                + sum(c["events"])
                + sum(c[k] for k in ("rooms", "actors", "patch", "padding"))
                == CAP
            )
            base = None
            for name in METHODS:
                r = entry["results"][name]
                w = verify(PACKETS / str(i) / v / name, r["sha256"]).read_bytes()
                if base is None:
                    base = w[32:]
                assert w[32:] == base and len(w) == CAP and not any(w[CAP - c["padding"] :])
            ref = entry["results"]["reference"]
            rows.append(
                dict(
                    source=i,
                    version=v,
                    **{k: c[k] for k in c if k != "events"},
                    events=sum(c["events"]),
                    **{k: ref[k] for k in ("ref_error", "ref_facts", "ref_clauses")},
                )
            )
    return rows


def report():
    new = [json.loads((DEST / f"{i:02}.json").read_text()) for i in range(TOTAL)]
    old = [json.loads((STORE / f"{i:02}.json").read_text()) for i in range(TOTAL)]
    w = weights(np.zeros(TOTAL), 206177)
    cost = check(new)
    metrics = {}
    rows = []
    for method in [*METHODS, "reference"]:
        metrics[method], data = summarize(new, method, w, True)
        rows.extend(data)
    for method in [*RIVALS, "ode"]:
        metrics["old_" + method], data = summarize(old, method, w, False)
        if method in ("ode", "mean", "stack", "point", "deep"):
            rows.extend(data)
    tests = {
        "original_rrse",
        "edited_rrse",
        "neighbor",
        *(q + "_" + t for q in ("verified", "both") for t in TASK),
    }
    comparisons = []
    for metric in metrics["ode"]:
        higher = not metric.endswith(("rrse", "centered")) and metric != "neighbor"
        scores = {m: s[metric] for m, s in metrics.items()}
        for panel, rivals in [
            ("all", [*SELECTED, *["old_" + m for m in RIVALS]]),
            ("same", SELECTED),
            ("earlier", ["old_ode"]),
            ("reference", ["reference"]),
        ]:
            main = panel == "all" and metric in tests
            stat = diff(scores, rivals, 1 if higher else -1)
            if not main:
                stat.update(passes="", simultaneous_lo="", simultaneous_hi="")
            comparisons.append(dict(metric=metric, panel=panel, primary=int(main), **stat))
            if main:
                print(
                    metric,
                    stat["rival"],
                    *[round(stat[k], 5) for k in ("score", "best", "gain", "lo", "hi")],
                )
    assert sum(a["primary"] for a in comparisons) == 9
    save_csv(ROOT / "reserve-comparisons.csv", comparisons)
    save_csv(ROOT / "reserve-scores.csv", rows)
    save_csv(ROOT / "reserve-costs.csv", cost)
    aliases = json.loads((ROOT / "reserve-alias.json").read_text())
    alias_report = {}
    for m in next(iter(aliases.values()))["results"]:
        seen = set()
        count = 0
        for room, group in aliases.items():
            r = group["results"][m]
            packet = verify(PACKETS / "alias" / room / m, r["sha256"]).read_bytes()
            assert len(packet) == CAP
            seen.add(packet)
            count += int(r["verified"])
        alias_report[m] = dict(records=len(seen), verified=count)
    save_json(
        ROOT / "reserve-checks.json",
        dict(
            aliases=alias_report,
            versions=len(cost),
            **{
                k: sum(r[k] for r in cost)
                for k in ("shortfall", "adjusted", "omitted", "ref_facts", "ref_clauses")
            },
            affected=sum(int(r["omitted"] > 0) for r in cost),
            ref_error=max(r["ref_error"] for r in cost),
        ),
    )


if __name__ == "__main__":
    report()
