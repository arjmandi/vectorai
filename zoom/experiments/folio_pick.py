"""Inspect the four pilot stories under their completed call schedules."""

from src.folio_run import read_receipts, table
from src.folio_score import charges, diagnose, labels, local_average, retrieval, summarize


def report(items, truth):
    rows = []
    local = []
    for x, ref in items:
        rows.extend(summarize(x, truth, ref.labels()))
        local.extend(diagnose(x))
    heads = [
        local_average([r for r in local if r["name"] == k])
        for k in sorted({r["name"] for r in local})
    ]
    primary = charges(rows)
    return rows, primary, local, heads


def main():
    read_receipts(["PILOT", "PICK-CODE"])
    items = retrieval("pilot", "train", range(4))
    rows, primary, local, heads = report(items, labels("train"))
    if len(primary) != 19 or len(rows) != 76 or len(heads) != 17 or len(local) != 68:
        raise ArithmeticError("Wrong pilot menu")
    for key, output in zip(
        ("frames", "summary", "errors", "heads"), (rows, primary, local, heads), strict=True
    ):
        table("pilot_" + key, output)
    for r in primary:
        print(
            r["name"],
            r["n"],
            *(round(r[k], 4) for k in ("accuracy", "kl", "ratio", "build", "serve", "wall")),
            flush=True,
        )


if __name__ == "__main__":
    main()
