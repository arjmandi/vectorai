"""Full panel only. Resample whole paid documents and reselect all rivals."""

import argparse
import json
from collections import Counter

import numpy as np
from qa_report import draws, gain
from relation_design import MENU
from relation_run import DRAWS, PRIMARY, SEED, lock
from relation_trial import DIRECT, MEASURE, MODES, STATIC, checked, names
from surface_fit import ROOT
from turn_report import values

from common import save_csv, save_json

ELIGIBLE = (*DIRECT, *STATIC, "policy")
OTHERS = tuple(k for k in MODES if k != "field") + ("policy",)
PANELS = (
    ("direct", ELIGIBLE),
    ("all_methods", OTHERS),
    ("teacher", ("teacher",)),
    ("generic", STATIC),
    ("local", ("row", "prior")),
    ("one", ("once", "single", "frozen")),
    ("counts", ("copy",)),
    ("attention", ("text",)),
    ("equal_calls", ("tied",)),
)
ADJUST = len(MENU) * len(PRIMARY)


def policy(row):
    # Avoid using the earlier recurrence study's list of arms for selector cost.
    results = row["outcomes"]
    best = results[row["selected"]]
    cost = best["write"]["pre_s"] + sum(results[k]["write"]["fit_s"] for k in DIRECT)
    return dict(
        row, outcomes={**results, "policy": dict(best, write=dict(best["write"], write_s=cost))}
    )


def discordant(rows, winner):
    counts = Counter()
    first = {}
    witnesses = []
    for r in rows:
        rec = r["outcomes"]
        for j, q in enumerate(rec["field"]["trace"]):
            rivals = [m for m in ELIGIBLE if rec[m]["trace"][j]["verified"]]
            ref = r["teacher"]["trace"][j]
            f = q["verified"]
            d = winner in rivals
            events = [
                "both" if f and d else "neither" if not (f or d) else "field" if f else "direct"
            ]
            if f and not rivals:
                events.append("only_field")
                witnesses.append(
                    dict(i=r["i"], qid=q["qid"], range=q["range"], teacher=ref["verified"])
                )
            if not f and ref["verified"]:
                events.append("broke")
            if f and not ref["verified"]:
                events.append("gained")
            for key in events:
                counts[key] += 1
                first.setdefault(
                    key,
                    dict(
                        i=r["i"],
                        qid=q["qid"],
                        field=q,
                        teacher=ref,
                        other=rec[winner]["trace"][j],
                        verified_rivals=rivals,
                    ),
                )
    return dict(best=winner, counts=dict(counts), first=first, all_exclusive=witnesses)


def collect(cap, archived=False):
    pin = lock(archived=archived)
    cases = json.loads((ROOT / "relation-blocks.json").read_text())["held"]["rows"]
    rows = []
    for i, source in enumerate(cases):
        path, folder = names("held", i, cap)
        if not path.is_file():
            raise ValueError(f"Panel incomplete at document {i}")
        rows.append(checked(path, source, "held", i, cap, pin, None if archived else folder))
    return rows


def aggregate(entries, cap):
    rows = [policy(r) for r in entries]
    ids = [r["group"] for r in rows]
    if not len(ids) == len(set(ids)):
        raise ValueError("Invalid collection groups")
    seed = SEED + cap
    w = draws(ids, seed)
    assert w.shape == (DRAWS + 1, len(rows))
    scores = {}
    summary = []
    times = []
    for m in ("teacher", "field", *OTHERS):
        scores[m], r, t = values(w, rows, m)
        summary.append(r)
        t.update(peak_mlx="" if m == "teacher" else max(x["outcomes"][m]["peak_mlx"] for x in rows))
        times.append(t)
    contrasts = []
    for key in scores["field"]:
        sign = -1 if key in ("rrse", "raw_error", "lost") else 1
        stats = {k: v[key] for k, v in scores.items()}
        for panel, opponents in PANELS:
            main = panel == "direct" and key in PRIMARY
            s = gain(stats, "field", opponents, sign, ADJUST if main else 1)
            if not main:
                s.update(sim_lo="", sim_hi="", passes="")
            contrasts.append(dict(metric=key, panel=panel, primary=int(main), **s))
    core = [x for x in contrasts if x["primary"]]
    assert len(core) == len(PRIMARY)
    rival = next(x["rival"] for x in core if x["metric"] == "verified")
    fees = [r["outcomes"]["field"]["write"]["rate"] for r in rows]
    policy_counts = dict(Counter(x["selected"] for x in rows))
    audit = dict(
        cap=cap,
        documents=len(rows),
        groups=len(set(ids)),
        seed=seed,
        draws=DRAWS,
        bytes=cap * len(rows),
        source_bytes=sum(x["source_bytes"] for x in rows),
        header=sum(c["header"] for c in fees),
        regions=sum(c["regions"] for c in fees),
        sign_bits=sum(c["signs"] for c in fees),
        padding=sum(c["padding"] for c in fees),
        encoding_s=sum(r["encoded_s"] for r in rows),
        elapsed_s=sum(r["elapsed_s"] for r in rows),
        writer_peak=max(r["writer_peak"] for r in rows),
        writer_peak_mlx=max(r["writer_peak_mlx"] for r in rows),
        selector=policy_counts,
        packets=len(rows) * len(MODES),
        selection={
            k: np.bincount(
                [r["outcomes"][k]["write"]["index"] for r in rows], minlength=2 * len(MENU[cap])
            ).tolist()
            for k in MEASURE
        },
        passed=sum(int(x["passes"]) for x in core),
        discordance=discordant(rows, rival),
    )
    assert (
        8 * audit["bytes"]
        == 8 * (audit["header"] + audit["regions"] + audit["padding"]) + audit["sign_bits"]
    )
    return summary, times, contrasts, audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cap", type=int, choices=MENU)
    parser.add_argument("--archived", action="store_true")
    args = parser.parse_args()
    entries = collect(args.cap, args.archived)
    a, b, c, d = aggregate(entries, args.cap)
    prefix = f"relation-held-{args.cap}-"
    for name, data in [("summary", a), ("costs", b), ("comparisons", c)]:
        save_csv(ROOT / (prefix + name + ".csv"), data)
    save_json(ROOT / (prefix + "audit.json"), d)
    print("verified", len(entries), d["packets"], flush=True)


if __name__ == "__main__":
    main()
