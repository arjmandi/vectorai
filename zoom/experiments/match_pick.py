"""Grade the entire frozen pilot using labels only after both passes and all timings."""

import csv

from src.folio_data import ROOT, digest
from src.folio_run import table
from src.folio_score import labels, retrieval
from src.match_menu import pilot
from src.match_score import articles, diagnostics, overall, pooled, verify

from .match_trial import PILOT, SEED, checks, verify_files


def confirm(x, menu):
    with (ROOT / f"results/folio_{PILOT}_check_{x['article']}.csv").open() as f:
        control = list(csv.DictReader(f))
    expected = checks(x, menu)
    if [{k: str(v) for k, v in t.items()} for t in expected] != control:
        raise ValueError("Inconsistent parity check")


def main():
    verify_files("pilot")
    for name in ("PILOT", "PICK-CODE"):
        for line in (ROOT / f"MATCH-{name}.sha256").read_text().splitlines():
            sha, path = line.split()
            if digest((ROOT / path).read_bytes()) != sha:
                raise ArithmeticError("Unexpected change at " + path)
    items = retrieval(PILOT, "train", range(4))
    menu = pilot()
    records = []
    local = []
    calls = []
    for x, ref in items:
        verify(
            x,
            menu,
            SEED + ref.article,
            ref.requests()["tails"],
            512,
            dict(chunk=512, limit=128, dual=True),
        )
        confirm(x, menu)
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
        raise ValueError("Incomplete panel")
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


if __name__ == "__main__":
    main()
