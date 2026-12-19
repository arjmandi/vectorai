"""Question-blind writing on CPU with the actual first-layer weights. No labels."""

import csv
from collections import defaultdict
from math import sqrt

import mlx.core as mx

from src.folio_data import FOLDER, ROOT
from src.folio_handles import references
from src.folio_run import read_receipts
from src.orbit_first import build, evaluate


def write(tag, rows):
    with (ROOT / "results" / ("orbit_" + tag + ".csv")).open("w") as f:
        out = csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)


def summarize(rows):
    by = defaultdict(dict)
    for t in rows:
        key = (t["article"], t["head"])
        book = by[t["method"]]
        if key in book:
            raise ValueError("Repeated comparison")
        book[key] = t
    summary = []
    for name, group in by.items():
        if group.keys() != by["full"].keys():
            raise ValueError("Unmatched head panels")

        def total(tag, group=group):
            return sum(t[tag] for t in group.values())

        def beats(tag, ref, group=group):
            return sum(int(group[k][tag] < by[ref][k][tag]) for k in group)

        row = dict(
            method=name,
            groups=len(group),
            n=total("n"),
            response=sqrt(total("error") / total("norm")),
            rate=sqrt(total("error_rate") / total("norm_rate")),
            vs_keydiff=beats("error", "keydiff"),
            vs_source=beats("error", "source_future_response"),
            vs_repeat=beats("error", "repeat_response"),
            vs_pair=beats("error", "source_future_pair"),
            change="",
            change_rate="",
            logit="",
            logit_rate="",
            vs_fold="",
            cost="",
        )
        first = next(iter(group.values()))
        if first["extra"] != "":
            row.update(
                change=sqrt(total("extra") / total("parent")),
                change_rate=sqrt(total("extra_rate") / total("parent_rate")),
                logit=sqrt(total("centered") / total("n")),
                logit_rate=sqrt(total("centered_rate") / total("n")),
                vs_fold=beats("extra", "fold"),
            )
        if first["penalty"] != "":
            row.update(cost=total("penalty") / len(group))
        summary.append(row)
    return summary


def main():
    from mlx_lm.utils import load_model

    from experiments.generate import check

    read_receipts(["PLAN", "INPUT-CODE", "INPUTS", "FIT-CODE", "READ-CODE", "SERVICE-CODE"])
    check()
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(96 * 1024**2)
    mx.random.seed(398970)
    model, _ = load_model(FOLDER, lazy=True)
    records = []
    for ref in references("train")[:4]:
        print("writing", ref.article, flush=True)
        mem = build(model, ref.open())
        if len(mem) != 25 or mem["full"].bank.key.dtype != mx.bfloat16:
            raise ValueError("Expected 25 cases in original precision")
        print("reading", ref.article, flush=True)
        rows = evaluate(model, ref.article, mem, ref.requests()["tails"])
        if len(rows) != len(mem) * 8:
            raise ValueError("Unexpected number of heads")
        records.extend(rows)
        print("done", ref.article, mx.get_peak_memory(), flush=True)
        del mem
    summary = summarize(records)
    write("first", records)
    write("first_pool", summary)
    for r in summary:
        print(r["method"], round(r["response"], 6), round(r["rate"], 6), flush=True)


if __name__ == "__main__":
    main()
