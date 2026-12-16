"""Training-only bounded fit comparisons. Labels are accessed in a separate process."""

import argparse
import csv
from collections import Counter

from src.bary_audit import COPIES, require
from src.bary_run import run
from src.bary_writer import pilot
from src.folio_data import ROOT, digest
from src.folio_handles import references
from src.folio_run import device, inventory, persist, table
from src.folio_score import labels, retrieval
from src.match_menu import chart
from src.match_run import drift
from src.match_score import articles, diagnostics, overall, pooled, verify

from .match_drift import check_seals

STUDY = "bounded"
SEED = 539170
OPTS = dict(chunk=512, limit=128, dual=True)
PAIRS = {"native": "full", **COPIES}


def locked(*names):
    check_seals("DRIFT-CODE", "PICK-CODE")
    for suffix in names:
        for record in (ROOT / f"BARY-{suffix}.sha256").read_text().splitlines():
            sha, path = record.split()
            if digest((ROOT / path).read_bytes()) != sha:
                raise ArithmeticError("Changed input " + path)


def validate(x, ref):
    short = x["short"]
    if ref.split != "train" or ref.article not in range(4) or ref.article != x["article"]:
        raise ValueError("Unexpected article")
    size = 32 if short else 192
    menu = pilot(size)
    if (
        set(x["writer"]["methods"]) != set(chart(menu))
        or Counter(t["name"] for t in x["calls"]) != {name: x["n"] for name in chart(menu)}
        or x["n"] < 1
    ):
        raise ValueError("Incomplete panel")
    if short:
        if x["prefix"] != 384 or x["n"] != 2 or x["writer"]["probes"] != 96:
            raise ValueError("Invalid warm-up")
    else:
        verify(x, menu, SEED + ref.article, ref.requests()["tails"], 512, OPTS)
    require(x["audit"], [z.name for z in menu], ref.article, size * 288)
    diagnostics(x)
    rows = []
    for a, b in PAIRS.items():
        delta, changed = drift(x["calls"], a, b)
        if a == "native" and delta > 0.5:
            raise ArithmeticError("Unstable reference")
        rows.append(
            dict(
                article=ref.article,
                n=x["n"],
                first=a,
                second=b,
                max_drift=delta,
                changes=changed,
                nonzero=int(delta > 0.0),
            )
        )
    return rows


def confirm(x, ref):
    if x["short"]:
        raise ValueError("Warm-up cannot be graded")
    expected = validate(x, ref)
    with (ROOT / f"results/folio_bounded_parity_{ref.article}.csv").open() as f:
        control = list(csv.DictReader(f))
    if [{k: str(v) for k, v in row.items()} for row in expected] != control:
        raise ArithmeticError("Parity table changed")


def execute(resume):
    if resume not in range(4):
        raise ValueError("Invalid next story")
    for x, ref in retrieval(STUDY, "train", range(resume)):
        confirm(x, ref)
    cohort = references("train")
    net, opening = device()
    x = run(net, cohort[0], 96, pilot(32), SEED - 1, short=True, **OPTS)
    warm = validate(x, cohort[0])
    table("bounded_warm" + (f"_{resume}" if resume else ""), warm)
    print("verified", opening, [r["max_drift"] for r in warm], flush=True)
    del x
    for ref in cohort[resume:4]:
        x = run(net, ref, 512, pilot(), SEED + ref.article, **OPTS)
        rows = validate(x, ref)
        record = inventory(x, persist(STUDY, ref.article, x))
        del record["audit"]
        table(f"bounded_{ref.article}", [dict(opening=opening, **record)])
        table(f"bounded_parity_{ref.article}", rows)
        confirm(x, ref)
        print(
            "saved",
            ref.article,
            record["seconds"],
            record["sha256"],
            [r["max_drift"] for r in rows],
            [r["changes"] for r in rows],
            flush=True,
        )


def grade():
    locked("PILOT")
    items = retrieval(STUDY, "train", range(4))
    records = []
    errors = []
    bounds = []
    calls = []
    for x, ref in items:
        confirm(x, ref)
        errors.extend(diagnostics(x))
        bounds.extend(x["audit"])
        calls.extend(x["calls"])
    truth = labels("train")
    for x, ref in items:
        records.extend(articles(x, truth, ref.labels()))
    metrics = overall(records, calls)
    heads = pooled(errors)
    n = len(chart(pilot()))
    if (
        n != 31
        or len(calls) != 66 * n
        or len(bounds) != 4 * (n - 4)
        or len(metrics) != n
        or len(errors) != 4 * len(heads)
    ):
        raise ValueError("Incomplete comparison")
    for name, rows in zip(
        ("frames", "summary", "errors", "heads", "bounds"),
        (records, metrics, errors, heads, bounds),
        strict=True,
    ):
        table("bounded_" + name, rows)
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
    locked("PLAN", "CHECK-CODE", "NUMBERS", "TRIAL-PLAN", "TRIAL-CODE")
    if args.phase == "pilot":
        execute(args.resume)
    else:
        if args.resume:
            raise ValueError("Grade all articles together")
        grade()


if __name__ == "__main__":
    main()
