"""Choose thresholds using training-reserve scores and answers only."""

import csv
from dataclasses import asdict
from hashlib import sha256
from time import perf_counter

import numpy as np

from src.data import RESULTS
from src.edge_data import digest
from src.enumeration import canonical, intervals, records
from src.enumeration_price import counts
from src.tally_choice import Decision, Search, best, select
from src.tally_data import STAGES
from src.tally_io import load, predictions, weights
from src.vertex_study import verify

from .common import write
from .enumeration_fetch import verify as check_source


def table(name):
    with (RESULTS / f"tally_{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def checks():
    for key in ("PLAN", "CHOICE", "CHOICE-CODE", "LEARN", "FIT"):
        verify(f"TALLY-{key}.sha256")
    check_source("MultiSpanQA_expand_data.zip")


def model_ids():
    truth = {int(r["epoch"]): r["model_hash"] for r in table("fit")}
    if set(truth) != set(range(1, 5)):
        raise ValueError("Check epochs")
    return truth


def data_for(split):
    if split == "reserve":
        out = [r for r in records("train") if r.x.held]
        if len(out) == 1574:
            return out
    elif split == "valid":
        out = list(records("valid", labeled=False))
        if len(out) == 1959 and all(not r.tags for r in out):
            return out
    raise ValueError("Wrong observation group")


def read(data, split, epoch):
    name = "fit" if split == "reserve" else "observed"
    (row,) = [x for x in table(name) if int(x["epoch"]) == epoch]
    if (
        split != row["observed"]
        or len(data) != int(row["requests"])
        or row["model_hash"] != model_ids()[epoch]
    ):
        raise ValueError("Observation identity changed")
    return load(predictions(split, epoch), data, row["model_hash"], row["output_hash"])


def frozen():
    verify("TALLY-SELECTED.sha256")
    settings = {x["method"]: Decision.parse(x) for x in table("selection")}
    if (
        len(settings) != 18
        or len({v.epoch for k, v in settings.items() if not k.endswith("_free")}) != 1
    ):
        raise ArithmeticError("Wrong decision set")
    return settings


def check_direct(data, raw, scores):
    # Recompute the final four choices at each epoch without the vectorized sweep.
    for q in scores.values():
        hits = np.zeros(3, np.int64)
        for r, y in zip(data, raw, strict=True):
            target = canonical(r.x, intervals(r.tags))
            chosen = q.dec.decide(r.x, y)["center"]
            hits += counts(target, canonical(r.x, chosen))
        if tuple(hits) != (q.hits, q.shown, q.exact):
            raise ArithmeticError(f"Different aggregate under scalar replay {q.dec} {hits}")


def choose(data, raw, epoch, depth):
    start = perf_counter()
    group = Search()
    k = STAGES.index(depth)
    for idx, (r, (s, h)) in enumerate(zip(data, raw, strict=True), 1):
        group.add(r, s[k], h[k])
        if idx in (16, 300, 800, 1200, len(data)):
            print(
                "sweep",
                epoch,
                depth,
                idx,
                group.rows,
                group.peak,
                round(perf_counter() - start, 3),
                flush=True,
            )
    stats = best(group.options(depth, epoch))
    check_direct(data, raw, stats)
    ident = sha256(
        group.menu.astype("<i8").tobytes() + group.paths.astype("<i8").tobytes()
    ).hexdigest()
    audit = dict(
        epoch=epoch,
        depth=depth,
        n=group.n,
        names=group.rows,
        largest=group.peak,
        configs=(group.menu.size + group.paths.size) // 3,
        sha256=ident,
        seconds=perf_counter() - start,
    )
    return stats, audit


def main():
    checks()
    data = data_for("reserve")
    results = {}
    groups = []
    rows = []
    for epoch, h in model_ids().items():
        if digest(weights(epoch)) != h:
            raise ArithmeticError("Wrong model snapshot")
        raw = read(data, "reserve", epoch)
        for depth in STAGES:
            scores, log = choose(data, raw, epoch, depth)
            results[epoch, depth] = scores
            groups.append(log)
            rows.extend(dict(method=name, **q.row()) for name, q in scores.items())
    selected = select(results)
    write("tally_search", groups)
    write("tally_reserve", rows)
    write("tally_selection", [dict(method=k, **asdict(q)) for k, q in selected.items()])
    print("chosen", selected["count12"], flush=True)


if __name__ == "__main__":
    main()
