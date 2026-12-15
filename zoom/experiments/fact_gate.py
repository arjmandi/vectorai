"""Freeze article purchase prices with questions in a practice split of training."""

import csv
import sys
from dataclasses import asdict
from itertools import batched
from time import perf_counter

from src.fact_decide import Evidence
from src.fact_history import Registry
from src.fact_offer import predict, proposal
from src.fact_prices import METHODS, schedule

from .common import RESULTS, write
from .fact_downstream import prepare
from .fact_history import REGISTRY
from .fact_roster import checked
from .fact_stack import lexicon
from .fact_targets import CHEAP, load


def offers(data, history, terms, cheap=CHEAP):
    return tuple(
        proposal(location, fact, history, terms)
        for location, fact in zip(data.locations[cheap], data.store, strict=True)
    )


def fit(release):
    name = release + "_probe"
    start = perf_counter()
    terms = lexicon()
    registry = Registry.load(REGISTRY)
    readers = prepare(name, CHEAP, [])
    models = load(release)
    groups = []
    for group in batched(checked(name, "average"), 512):
        inputs = [
            offers(Evidence.create(p, f, registry, readers), registry, terms)
            for p, _key, f in group
        ]
        groups.extend(predict(models, inputs))
    rows = []
    for method in METHODS:
        for rec in schedule(groups, method):
            rows.append(dict(release=release, method=method, n=len(groups), **asdict(rec)))
        print(method, rows[-1], round(perf_counter() - start, 3), flush=True)
    write(f"fact_{release}_prices", rows)


def prices(release):
    with (RESULTS / f"fact_{release}_prices.csv").open(newline="") as f:
        return {(r["method"], int(r["pct"])): float(r["fee"]) for r in csv.DictReader(f)}


if __name__ == "__main__":
    for job in sys.argv[1:]:
        fit(job)
