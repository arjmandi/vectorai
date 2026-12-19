"""Paired assessment with both versions kept inside each resampled collection."""

import argparse
import json
from collections import Counter

import numpy as np
from counter_data import MANIFEST
from counter_pilot import SIDES
from counter_reader import DIRECT
from counter_run import DRAWS, PRIMARY, SEED, lock
from counter_screen import RATES
from counter_trial import checked, names
from counter_write import ARMS
from qa_report import draws, gain
from surface_fit import ROOT

from common import save_csv, save_json

ALL = ("teacher", *ARMS, "selector")
RIVALS = tuple(m for m in ALL if m not in ("teacher", "field"))
ADJUST = len(RATES) * len(PRIMARY)


def arm(side, m):
    if m == "teacher":
        return side["teacher"]
    return side["outcomes"][side["selected"] if m == "selector" else m]


def pair(row, mode):
    a, b = [arm(row["sides"][s], mode) for s in SIDES]
    edits = [i * j for i, j in zip(a["edits"], b["edits"], strict=True)]
    wanted = set(row["targets"])
    results = dict(
        i=row["i"],
        method=mode,
        pieces=2 * row["n"],
        correct=a["top1"] + b["top1"],
        exact_both=a["exact_string"] * b["exact_string"],
        sse=a["sse"] + b["sse"],
        center=sum(s["center"] for s in row["sides"].values()),
        energy=sum(s["energy"] for s in row["sides"].values()),
        edits=len(edits),
        edited_both=sum(edits),
        targets=len(wanted),
        targets_both=sum(
            right for site, right in zip(row["positions"], edits, strict=True) if site in wanted
        ),
        questions=row["questions"],
        before=a["verified"],
        after=b["verified"],
    )
    pairs = list(zip(a["trace"], b["trace"], strict=True))
    results["both"] = sum(x["verified"] * y["verified"] for x, y in pairs)
    results["located"] = sum(x["located"] * y["located"] for x, y in pairs)
    results["exact"] = sum(x["exact"] * y["exact"] for x, y in pairs)
    for j, k in enumerate((48, 112, 224)):
        results[f"raw_{k}"] = sum(x["levels"][j] * y["levels"][j] for x, y in pairs)
    results["preserved"] = sum(
        x * y * z * t
        for x, y, z, t in zip(
            flags(row, mode, "before"),
            flags(row, mode, "after"),
            flags(row, "teacher", "before"),
            flags(row, "teacher", "after"),
            strict=True,
        )
    )
    return results


def flags(row, m, side):
    return [q["verified"] for q in arm(row["sides"][side], m)["trace"]]


def weigh(items, w):
    values = {
        k: w @ np.array([a[k] for a in items], dtype=float)
        for k in items[0]
        if k not in ("method", "i")
    }
    stats = {
        "rrse": 100 * np.sqrt(values["sse"] / values["center"]),
        "raw_error": 100 * np.sqrt(values["sse"] / values["energy"]),
    }
    for k in ("both", "located", "exact", "before", "after", "raw_48", "raw_112", "raw_224"):
        stats[k] = 100 * values[k] / values["questions"]
    stats["zoom_mean"] = (stats["raw_48"] + stats["raw_112"] + stats["raw_224"]) / 3
    for k, n in (("edited_both", "edits"), ("targets_both", "targets"), ("correct", "pieces")):
        stats[k] = 100 * values[k] / values[n]
    stats["exact_both"] = 100 * values["exact_both"] / w.sum(1)
    summary = dict(method=items[0]["method"], pairs=len(items))
    for k, v in values.items():
        summary[k] = float(v[0]) if k in ("sse", "energy", "center") else int(v[0])
    for k in ("rrse", "raw_error", "zoom_mean"):
        summary[k] = float(stats[k][0])
    return stats, summary


def cost(seq, mode):
    rows = [s for r in seq for s in r["sides"].values()]
    reads = [arm(s, mode) for s in rows]
    stages = [
        [arm(s, k)["write"] for k in (DIRECT if mode == "selector" else [mode])] for s in rows
    ]
    total = sum(sum(w["write_s"] for w in group) for group in stages)
    once = sum(sum(w["fit_s"] for w in group) + max(w["pre_s"] for w in group) for group in stages)
    ledger = Counter(header=0, regions=0, signs=0, rounding=0, body=0, padding=0)
    for row in reads:
        c = row["write"]["rate"]
        for k in ledger:
            ledger[k] += c.get(k, 0)
    paid = 2 * sum(r["cap"] for r in seq)
    assert (
        8 * paid
        == 8 * sum(ledger[k] for k in ("header", "regions", "body", "padding"))
        + ledger["signs"]
        + ledger["rounding"]
    )
    out = dict(
        method=mode,
        records=len(rows),
        total_bytes=paid,
        **dict(ledger),
        write_s=once,
        separate_s=total,
    )
    for k in ("read_s", "wall_s", "solve_s", "qa_s", "lex_s", "calls"):
        out[k] = sum(t[k] for t in reads)
    out.update(
        peak=max(t["peak"] for t in reads),
        peak_mlx=max(t["peak_mlx"] for t in reads),
        p95_read_s=float(np.quantile([t["read_s"] for t in reads], 0.95)),
    )
    return out


def disagreements(seq, best):
    counts = Counter(both=0, field=0, rival=0, neither=0, exclusive=0, gained=0, lost=0)
    examples = {}
    for row in seq:
        wins = {}
        for m in ALL:
            a, b = [flags(row, m, s) for s in SIDES]
            wins[m] = [x * y for x, y in zip(a, b, strict=True)]
        for j in range(row["questions"]):
            f, d, t = [wins[m][j] for m in ("field", best, "teacher")]
            k = ("neither", "rival", "field", "both")[2 * f + d]
            counts[k] += 1
            cases = [k]
            for key, hit in (
                ("gained", f and not t),
                ("lost", t and not f),
                ("exclusive", f and not any(wins[m][j] for m in RIVALS)),
            ):
                if hit:
                    counts[key] += 1
                    cases.append(key)
            for key in cases:
                if key not in examples:
                    before = row["sides"]["before"]["teacher"]["trace"][j]
                    examples[key] = dict(
                        i=row["i"], j=j, qid=before["qid"], succeeded=[m for m in ALL if wins[m][j]]
                    )
    return dict(counts=dict(counts), best=best, examples=examples)


def aggregate(seq, cap, ceilings):
    assert len(seq) == len(ceilings)
    seed = SEED + RATES.index(cap)
    w = draws([r["group"] for r in seq], seed)
    assert w.shape == (1 + DRAWS, len(seq))
    summaries = []
    metrics = {}
    table = []
    for mode in ALL:
        items = [pair(row, mode) for row in seq]
        for x, y in zip(items, ceilings, strict=True):
            if x["both"] > y["possible"]:
                raise ValueError("Exceeded deterministic prompt bound. Audit batch dependence.")
        table.extend(items)
        metrics[mode], summary = weigh(items, w)
        summaries.append(summary)
    tests = []
    for key in metrics["field"]:
        main = key in PRIMARY
        sign = -1 if key in ("rrse", "raw_error") else 1
        stats = {m: metrics[m][key] for m in ALL}
        record = gain(stats, "field", RIVALS, sign, ADJUST if main else 1)
        if not main:
            record.update(sim_lo="", sim_hi="", passes="")
        tests.append(dict(metric=key, primary=int(main), **record))
    winner = next(t["rival"] for t in tests if t["metric"] == "both")
    audit = dict(
        pairs=len(seq),
        records=2 * len(seq),
        questions=sum(r["questions"] for r in seq),
        groups=len(set(r["group"] for r in seq)),
        packets=2 * len(seq) * len(ARMS),
        raw_bytes=sum(s["source_bytes"] for r in seq for s in r["sides"].values()),
        cap=cap,
        total_bytes=len(seq) * 2 * cap,
        targets=sum(len(r["targets"]) for r in seq),
        changed=sum(len(r["positions"]) for r in seq),
        seed=seed,
        draws=DRAWS,
        family=ADJUST,
        passed=sum(t["passes"] for t in tests if t["primary"]),
        possible=sum(y["possible"] for y in ceilings),
        selector=dict(Counter(s["selected"] for r in seq for s in r["sides"].values())),
        discordance=disagreements(seq, winner),
        elapsed_s=sum(r["elapsed_s"] for r in seq),
        encoded_s=sum(s["encoded_s"] for r in seq for s in r["sides"].values()),
        writer_peak=max(r["writer_peak"] for r in seq),
        writer_peak_mlx=max(r["writer_peak_mlx"] for r in seq),
    )
    return audit, summaries, tests, [cost(seq, m) for m in ALL if m != "teacher"], table


def collect(cap, archived=False, dev=False):
    pin = "development" if dev else lock(archived=archived)
    scope = "dev" if dev else "held"
    spec = json.loads(MANIFEST.read_text())[scope]
    rows = spec["rows"][:1] if dev else spec["rows"]
    seq = []
    for i, source in enumerate(rows):
        path, folder = names(scope, i, cap)
        seq.append(checked(path, source, scope, i, cap, pin, None if archived else folder))
    return seq


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cap", type=int, choices=RATES)
    parser.add_argument("--archived", action="store_true")
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    scope = "dev" if args.dev else "held"
    rows = collect(args.cap, args.archived, args.dev)
    limits = json.loads((ROOT / "counter-prompt-ceiling.json").read_text())[scope]["rows"]
    audit, summaries, tests, costs, table = aggregate(rows, args.cap, limits[: len(rows)])
    stem = f"counter-{scope}-{args.cap}"
    for label, items in (("summary", summaries), ("costs", costs), ("pairs", table)):
        save_csv(ROOT / f"{stem}-{label}.csv", items)
    if not args.dev:
        save_csv(ROOT / f"{stem}-comparisons.csv", tests)
    else:
        for key in ("passed", "draws", "family", "seed"):
            audit.pop(key)
    save_json(ROOT / f"{stem}-audit.json", audit)
    print(
        "archived" if args.archived else "verified",
        stem,
        audit["packets"],
        audit.get("passed", "development"),
        flush=True,
    )


if __name__ == "__main__":
    main()
