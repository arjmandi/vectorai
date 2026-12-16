"""Common article accounting for frozen readers that return one subset of paid replies."""

import csv
import gzip
import io
from collections import defaultdict

import numpy as np

from src.beacon import require
from src.beacon_field import SIZE
from src.beacon_record import PANELS
from src.beacon_stats import benchmark, totals
from src.data import RESULTS

from .beacon_test import aggregate
from .common import write
from .reader_replay import compare, load, records, verify

COLUMNS = ("intervals", "envelope", "paired", "decision")


def archive(stem, entries):
    path = RESULTS / (stem + "_articles.csv.gz")
    with gzip.GzipFile(filename=str(path), mode="wb", mtime=0) as f, io.TextIOWrapper(f) as stream:
        writer = csv.DictWriter(stream, fieldnames=next(iter(entries.values()))[0].keys())
        writer.writeheader()
        for v in entries.values():
            writer.writerows(v)
    data = load(stem)
    require(dict(entries) == dict(data), "Article sums changed")
    return data


def append_controls(data, references, queue):
    bank = dict(data)
    for k, v in load("beacon").items():
        if k.rsplit("_", 1)[0] in ("retrieval", "locator", "learned"):
            require(k not in bank, "Overwrote fixed depth")
            bank[k] = v
    count = len(data) + 27
    for study, names in references.items():
        store = load(study)
        for k in names:
            require(k in store and k not in bank, "Missing or duplicate reference " + k)
            bank[k] = store[k]
            count += 1
    require(
        len(queue) == len(set(queue)) and set(queue) <= set(bank) and len(bank) == count,
        "Comparison queue changed",
    )
    return bank


def rerun(stem, references, queue):
    data = load(stem)
    n = verify(data, records(stem + "_summary"))
    for name, rows in zip(
        COLUMNS, benchmark(append_controls(data, references, queue), queue), strict=True
    ):
        n += compare(records(stem + "_" + name), rows)
    return n


class Articles:
    def __init__(self):
        self.rows = defaultdict(list)
        self.counts = {}

    def add(self, panel, name, ledger, masks, tokens=None, scores=None):
        require((name, panel) not in self.counts and panel in PANELS, "Repeated panel or method")
        chosen = ledger.choose(masks) if scores is None else scores
        require(np.array_equal(chosen["reads"], SIZE[masks]), "Lost purchase")
        if tokens is not None:
            require(np.array_equal(chosen["tokens"], tokens), "Missing payment")
        self.counts[name, panel] = np.bincount(SIZE[masks], minlength=9)
        self.rows[name].extend(dict(panel=panel, method=name, **t) for t in totals(ledger, chosen))

    def publish(self, stem, references, queue):
        require(set(self.counts) == {(k, p) for k in self.rows for p in PANELS}, "Missing methods")
        data = archive(stem, self.rows)
        write(stem + "_summary", aggregate(data, self.counts, PANELS))
        for name, rows in zip(
            COLUMNS, benchmark(append_controls(data, references, queue), queue), strict=True
        ):
            write(stem + "_" + name, rows)
        return rerun(stem, references, queue)
