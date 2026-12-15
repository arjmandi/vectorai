"""Audit the work of an exact descending-bound search on the four known titles."""

import csv
import time
from collections import defaultdict

import numpy as np

from src.bearings_bank import ask_path
from src.compass import Packet, Reader
from src.data import RESULTS
from src.edge_data import digest
from src.rays_data import VOLUMES
from src.water import LIST, SHIFTS, Study

from .carriers_fit import open_table
from .common import write
from .widths_fit import FOLDER


def open_volume(b):
    shared = open_table("average")
    with (RESULTS / "widths_ready.csv").open() as f:
        selected = next(
            r for r in csv.DictReader(f) if int(r["book"]) == b and r["reader"] == "field"
        )
    file = FOLDER / f"{b}-{selected['candidate']}.vzc"
    if digest(file) != selected["sha256"]:
        raise ValueError("Wrong deployment")
    packet = Packet.read(file.read_bytes(), shared)
    with np.load(ask_path(b), allow_pickle=False) as f:
        asks = {k: f[k] for k in ("v", "ids", "ptr")}
    return shared, packet, asks


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        for b in (r["book"], "all"):
            groups[b, r["input"], r["name"]].append(r)
    results = []
    for (book, mode, choice), items in groups.items():
        total = {
            k: int(sum(r[k] for r in items))
            for k in (
                "terms",
                "vocabulary",
                "positions",
                "full",
                "aggregate",
                "postings",
                "verify",
                "work",
                "paragraphs",
                "revisit",
                "first",
                "same",
                "changed",
            )
        }
        worst = {k: float(max(r[k] for r in items)) for k in ("growth", "breach", "direct_error")}
        counted = total["work"]
        bill = total["full"]
        query = total["vocabulary"]
        n = len(items)
        ratio = np.array([r["ratio"] for r in items])
        results.append(
            dict(
                book=book,
                input=mode,
                name=choice,
                n=n,
                **total,
                **worst,
                ratio=counted / bill,
                combined=(counted + query) / (bill + query),
                candidates=total["revisit"] / total["paragraphs"],
                hit=total["first"] / (items[0]["k"] * n),
                same_fraction=total["same"] / n,
                median=np.median(ratio),
                p95=np.quantile(ratio, 0.95),
                over=int((ratio > 1).sum()),
            )
        )
    return results


def main():
    rows, times = [], []
    for b in VOLUMES:
        shared, p, q = open_volume(b)
        start = time.perf_counter()
        study = Study(shared, p)
        reader = Reader(shared, p)
        setup = time.perf_counter() - start
        for mode, query in (("context", q["v"]), ("static", shared.table[q["ids"]])):
            now = time.perf_counter()
            score = reader.score(query, q["ids"], q["ptr"])
            direct = time.perf_counter() - now
            now = time.perf_counter()
            for i, (a, c) in enumerate(zip(q["ptr"][:-1], q["ptr"][1:], strict=True)):
                res = study.audit(query[a:c], q["ids"][a:c], score[i])
                rows.extend(dict(book=b, input=mode, index=i, **v) for v in res)
            cost = time.perf_counter() - now
            times.append(dict(book=b, input=mode, setup=setup, direct=direct, audit=cost))
            print(b, mode, round(direct, 3), round(cost, 3), len(rows), flush=True)
    table = summarize(rows)
    if len(rows) != 406 * 2 * len(LIST) * len(SHIFTS):
        raise ValueError("Missing tests")
    winners = [
        min(
            [r for r in table if r["book"] == "all" and r["input"] == mode],
            key=lambda r: (r["work"], r["name"]),
        )
        for mode in ("context", "static")
    ]
    for r in winners:
        print(r, flush=True)
    write("water_visits", rows)
    write("water_scores", table)
    write("water_choice", winners)
    write("water_times", times)


if __name__ == "__main__":
    main()
