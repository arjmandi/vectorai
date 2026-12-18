"""Reprice every article score at actual charged and padded arithmetic."""

import sys
from collections import defaultdict

import numpy as np

from src.guten import check
from src.linden_bill import names
from src.linden_work import evaluate, price, rights
from src.pine import FRACTIONS, SELECTORS, Layout, predict, visible
from src.pine_data import Book, chunks
from src.sumac_data import table
from src.velocity_store import check_seals

from .common import write


def padded():
    book = Book.load("check")
    out = defaultdict(lambda: np.zeros(6, np.int64))
    for ix in chunks(book.data.lengths):
        p = book.data.batch(ix)
        forecast = book.inputs(ix, p)
        for t, f in [("full", 1.0), *((t, f) for t in SELECTORS for f in FRACTIONS)]:
            v = (
                (2 * visible(p.length)).astype("i1")
                if t == "full"
                else predict(forecast, p.length, t, f)
            )
            layout = Layout.make(p, v)
            bill = layout.bill()
            out[t, f] += np.array(
                [
                    bill["last"].sum(),
                    layout.final.size,
                    *[
                        bill[k].sum()
                        for k in (
                            "token_layers",
                            "attention_pairs",
                            "padded_layers",
                            "padded_pairs",
                        )
                    ],
                ],
                np.int64,
            )
    return out


def restore(stage):
    bills = padded() if stage == "check" else {}
    labels = []
    lookup = {}
    counts = np.zeros(48, np.int64)
    matrix = []
    panel = []
    for stem in ("pine", "aspen", "poplar", "laurel", "linden"):

        def key(x, stem=stem):
            return (
                stem,
                x["reader"],
                x.get("selector", x.get("method")),
                float(x["rate"]),
                x.get("mode", "omit"),
            )

        for r in table(stem + "_summary"):
            if r.get("stage", "check") != stage:
                continue
            k = key(r)
            check(k not in lookup and int(r["n"]) == 1024)
            last = None
            if stem == "pine":
                parts = bills[k[2:4]]
                check(
                    np.array_equal(
                        parts[2:],
                        [
                            int(r[t])
                            for t in (
                                "token_layers",
                                "attention_pairs",
                                "padded_layers",
                                "padded_pairs",
                            )
                        ],
                    )
                )
                last = parts[:2]
            bill = price(k, r, last)
            panel.append(
                dict(
                    stage=stage,
                    method=names(k),
                    rights=rights(k),
                    rate=k[3],
                    source=float(r["source"]),
                    f1=float(r["f1"]),
                    mac=bill[0],
                    padded_mac=bill[1],
                )
            )
            labels.append(k)
            matrix.append(bill)
            lookup[k] = np.full((48, 2), np.nan)
        for r in table(stem + "_articles"):
            if r.get("stage", "check") != stage:
                continue
            k = key(r)
            i = int(r["article"])
            check(0 <= i < 48 and int(r["n"]) > 0 and counts[i] in (0, int(r["n"])))
            counts[i] = int(r["n"])
            check(np.isnan(lookup[k][i]).all())
            lookup[k][i] = [float(r["source"]), float(r["f1"])]
    check(len(labels) == (318 if stage == "check" else 268))
    x = np.stack(list(lookup.values()), axis=1)
    check(counts.sum() == 1024 and np.isfinite(x).all())
    check(np.allclose(x.sum(0) / 1024, [[r["source"], r["f1"]] for r in panel], rtol=0, atol=1e-10))
    return panel, evaluate(stage, labels, np.array(matrix), x, counts)


def run(action):
    check(action in ("export", "verify"))
    check_seals(
        "LINDEN-WORK-PLAN",
        "LINDEN-WORK-CODE",
        "LINDEN-SCORES",
        "PINE-REPORT",
        "ASPEN-SCORES",
        "POPLAR-SCORES",
        "LAUREL-SCORES",
    )
    if action == "verify":
        check_seals("LINDEN-WORK")
    lists = dict(costs=[], equal_work=[], half_work=[])
    for split in ("tune", "check"):
        panel, (rows, cap) = restore(split)
        lists["costs"].extend(panel)
        lists["equal_work"].extend(rows)
        lists["half_work"].extend(cap)
    for k, data in lists.items():
        name = "linden_" + k
        if action == "export":
            write(name, data)
        check(table(name) == [{k: str(v) for k, v in x.items()} for x in data])
        print(name, len(data), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
