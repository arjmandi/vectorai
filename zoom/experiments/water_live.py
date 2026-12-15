"""Verify every returned passage, every open and every skip of the native reader."""

import csv
import json
import sys
import time
from collections import defaultdict

import numpy as np

from src.bearings import rank
from src.compass import Reader
from src.data import RESULTS
from src.edge_data import digest
from src.rays_data import VOLUMES
from src.water_live import MODES, Live

from .carriers_fit import open_table
from .common import write
from .shelves_plan import FOLDER, TITLES
from .shelves_read import question, records
from .water import open_volume

BOOKS = {"pilot": VOLUMES, "long": TITLES}
TOTAL = {"pilot": 406, "long": 1547}


def panels(name):
    if name not in BOOKS:
        raise ValueError("Check panel")
    return BOOKS[name]


def prepared(book):
    if book in VOLUMES:
        return open_volume(book)
    if book not in TITLES:
        raise ValueError("Unknown title")
    shared = open_table("average")
    p = records(shared, book)["field"]
    v, ids, ptr = question(book)
    return shared, p, {"v": v, "ids": ids, "ptr": ptr}


def reference(book, shared, p, q, mode, u):
    if book in TITLES:
        path = FOLDER / f"orders-{book}.npz"
        m = json.loads((FOLDER / f"read-{book}.json").read_bytes())
        if digest(path) != m["choices"] or digest(FOLDER / f"sealed-{book}.json") != m["record"]:
            raise ValueError("Wrong saved order")
        with np.load(path, allow_pickle=False) as f:
            return f["field" if mode == "context" else "static_field"][:, :8].copy(), None
    original = Reader(shared, p).score(u, q["ids"], q["ptr"])
    return rank(original, 8), original


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        for b in (r["book"], "all"):
            groups[b, r["input"], r["mode"]].append(r)
    table = []
    for (b, mode, top), part in groups.items():
        total = {
            k: sum(r[k] for r in part)
            for k in (
                "rows",
                "types",
                "pairs",
                "aggregate",
                "postings",
                "verify",
                "cost",
                "groups",
                "opened",
                "forced",
                "fallbacks",
                "set_cert",
                "order_cert",
                "changed",
                "different_set",
                "finite_changes",
            )
        }
        maxima = {
            k: max(r[k] for r in part)
            for k in ("breach", "increase", "weight_shift", "score_shift")
        }
        ratio = np.array([r["fraction"] for r in part])
        table.append(
            dict(
                book=b,
                input=mode,
                mode=top,
                n=len(part),
                **total,
                **maxima,
                fraction=total["cost"] / total["pairs"],
                combined=(total["cost"] + total["types"]) / (total["pairs"] + total["types"]),
                candidates=total["opened"] / total["groups"],
                median=np.median(ratio),
                p95=np.quantile(ratio, 0.95),
                over=int((ratio > 1).sum()),
            )
        )
    return table


def validate_earlier(rows):
    with (RESULTS / "water_visits.csv").open() as f:
        baseline = {
            (int(r["book"]), r["input"], int(r["index"]), int(r["limit"])): r
            for r in csv.DictReader(f)
            if r["normalization"] == "arithmetic" and int(r["limit"]) in MODES
        }
    if len(baseline) != len(rows):
        raise ValueError("Missing pilot comparisons")
    for item in rows:
        r = baseline[item["book"], item["input"], item["index"], item["mode"]]
        for k, old in (("pairs", "full"), ("aggregate", "aggregate"), ("types", "vocabulary")):
            if int(r[old]) != item[k]:
                raise ValueError("Roster changed after diagnostic")
        for key, old in (("opened", "revisit"), ("postings", "postings"), ("cost", "work")):
            item["delta_" + key] = item[key] - int(r[old])


def main(name):
    rows, times = [], []
    for b in panels(name):
        shared, p, q = prepared(b)
        start = time.perf_counter()
        study = Live(shared, p)
        setup = time.perf_counter() - start
        r = study.post
        summary = dict(
            book=b,
            positions=len(p.ids),
            paragraphs=len(r.n),
            types=len(r.ids),
            pairs=r.hist.nnz,
            count_bytes=study.index.bytes(),
            dense_bytes=study.table.nbytes + study.transform.nbytes + p.coef.nbytes,
            setup=setup,
        )
        for key, u in (("context", q["v"]), ("static", shared.table[q["ids"]])):
            now = time.perf_counter()
            ref, original = reference(b, shared, p, q, key, u)
            if len(ref) + 1 != len(q["ptr"]):
                raise ValueError("Mismatched queries")
            prior = time.perf_counter() - now
            now = time.perf_counter()
            for i, (a, c) in enumerate(zip(q["ptr"][:-1], q["ptr"][1:], strict=True)):
                mass = p.idf(q["ids"][a:c])
                req = study.form(u[a:c], q["ids"][a:c])
                scores, chosen, detail = study.audit_finite(req)
                delta = float(np.abs(scores - original[i]).max()) if original is not None else -1
                row = dict(
                    book=b,
                    input=key,
                    index=i,
                    changed=int((ref[i] != chosen).any()),
                    different_set=int(set(ref[i]) != set(chosen)),
                    finite_changes=0,
                    weight_shift=float(np.abs(req.weight - mass / mass.sum()).sum()),
                    score_shift=delta,
                )
                rows.extend(dict(**row, **v) for v in detail)
            elapsed = time.perf_counter() - now
            summary[key + "_original"] = prior
            summary[key + "_audit"] = elapsed
            print(b, key, len(ref), round(elapsed, 3), len(rows), flush=True)
        times.append(summary)
    if len(rows) != TOTAL[name] * 2 * len(MODES):
        raise ValueError("Missing comparisons")
    if name == "pilot":
        validate_earlier(rows)
    table = summarize(rows)
    for row in table:
        if row["book"] == "all":
            print(
                row["input"],
                row["mode"],
                round(row["fraction"], 6),
                row["changed"],
                row["order_cert"],
                flush=True,
            )
    write(f"water_{name}_visits", rows)
    write(f"water_{name}_audit", table)
    write(f"water_{name}_storage", times)


if __name__ == "__main__":
    main(sys.argv[1])
