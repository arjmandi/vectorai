"""Repeat the original ungraded pilot. Preserve every parity failure, also on restart."""

import argparse
import csv
from collections import Counter

import numpy as np

from src.folio_data import ROOT
from src.folio_handles import references
from src.folio_run import device, inventory, persist, table
from src.folio_score import labels, retrieval
from src.match_local import observe
from src.match_menu import chart, pilot
from src.match_run import drift, run
from src.match_score import articles, diagnostics, overall, pooled, verify

from .match_drift import check_seals
from .match_trial import PILOT, SEED, checks, smoke

PAIRS = (("native", "full"), ("last", "full"), ("no_pad", "published"), ("one_group", "published"))
KW = dict(chunk=512, limit=128, dual=True)


def parity(x, menu):
    if (
        set(x["writer"]["methods"]) != set(chart(menu))
        or Counter(t["name"] for t in x["calls"]) != {name: x["n"] for name in chart(menu)}
        or x["n"] < 1
    ):
        raise ValueError("Incomplete panel")
    rows = []
    for a, b in PAIRS:
        delta, changes = drift(x["calls"], a, b)
        if not np.isfinite(delta):
            raise ArithmeticError("Nonfinite score comparison")
        rows.append(
            dict(
                article=x["article"],
                n=x["n"],
                first=a,
                second=b,
                max_drift=delta,
                changes=changes,
                fail=int(delta > 0.5),
            )
        )
    try:
        original = checks(x, menu)
    except ArithmeticError as e:
        original = e.args[0]
        if not any(t["fail"] for t in rows) or len(original) != 1 + next(
            j for j, t in enumerate(rows) if t["fail"]
        ):
            raise
    else:
        if any(t["fail"] for t in rows):
            raise ArithmeticError("New rule incorrectly flags a passing result")
    if [{k: v for k, v in t.items() if k != "fail"} for t in rows[: len(original)]] != original:
        raise ArithmeticError("Changed original check")
    return rows


def confirm(x, ref, menu):
    if ref.split != "train" or ref.article not in range(4):
        raise ValueError("Training pilot only")
    verify(x, menu, SEED + ref.article, ref.requests()["tails"], 512, KW)
    expected = parity(x, menu)
    with (ROOT / f"results/folio_{PILOT}_check_{ref.article}.csv").open() as f:
        control = list(csv.DictReader(f))
    if [{k: str(v) for k, v in t.items()} for t in expected] != control:
        raise ValueError("Changed comparison record")
    if expected[0]["fail"]:
        raise ArithmeticError("Full reference exceeded the original limit")


def pilot_run(resume):
    if resume not in range(4):
        raise ValueError("Invalid next story")
    cohort = references("train")
    menu = pilot()
    for x, ref in retrieval(PILOT, "train", range(resume)):
        confirm(x, ref, menu)
        diagnostics(x)
    net, opening = device()
    _, short = smoke(net, cohort[0])
    print("verified", opening, short, flush=True)
    for ref in cohort[resume:4]:
        x = run(net, ref, 512, menu, SEED + ref.article, observe=observe, cold=True, **KW)
        i = ref.article
        record = inventory(x, persist(PILOT, i, x))
        table(f"{PILOT}_{i}", [dict(opening=opening, **record)])
        rows = parity(x, menu)
        table(f"{PILOT}_check_{i}", rows)
        confirm(x, ref, menu)
        print(
            "saved",
            i,
            record["seconds"],
            record["sha256"],
            [r["max_drift"] for r in rows],
            [r["changes"] for r in rows],
            flush=True,
        )


def grade():
    check_seals("PILOT")
    items = retrieval(PILOT, "train", range(4))
    menu = pilot()
    records = []
    local = []
    calls = []
    for x, ref in items:
        confirm(x, ref, menu)
        local.extend(diagnostics(x))
        calls.extend(x["calls"])
    truth = labels("train")
    for x, ref in items:
        records.extend(articles(x, truth, ref.labels()))
    metrics = overall(records, calls)
    heads = pooled(local)
    if (
        len(calls) != 66 * 43
        or len(metrics) != 43
        or len(records) != 4 * 43
        or len(local) != 4 * len(heads)
    ):
        raise ValueError("Incomplete original panel")
    for tag, rows in zip(
        ("frames", "summary", "errors", "heads"), (records, metrics, local, heads), strict=True
    ):
        table(PILOT + "_" + tag, rows)
    for r in metrics:
        print(
            r["name"],
            r["n"],
            *(
                round(r[k], 5)
                for k in ("accuracy", "kl", "ratio", "mac_ratio", "read_ratio", "total_ratio")
            ),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["pilot", "grade"])
    parser.add_argument("--resume", type=int, default=0)
    args = parser.parse_args()
    check_seals("PICK-CODE", "DRIFT-PLAN", "DRIFT-CODE", "DRIFT", "REPEAT-CODE")
    if args.phase == "pilot":
        pilot_run(args.resume)
    else:
        if args.resume:
            raise ValueError("Grade all four stories together")
        grade()


if __name__ == "__main__":
    main()
