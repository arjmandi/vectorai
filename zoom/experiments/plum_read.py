"""Compute all candidate forecasts on the same recorded passages without grading."""

import sys
import time

import numpy as np

from src.data import CACHE
from src.plum import BITS, MEASURES, READERS, RULES, TEMPERATURE, Source
from src.plum_data import Offers
from src.rowan import check
from src.velocity_store import check_seals
from src.yew import SPLITS

from .ash_read import open_collection, store
from .common import tokens, write

HOME = CACHE / "plum"


def file(stage):
    return HOME / (stage + ".npz")


def evaluate(offers, docs):
    n = len(offers.pages)
    shape = (n, len(READERS), len(TEMPERATURE), len(BITS))
    choices = np.full((*shape, len(RULES), 2), -1, dtype=np.int16)
    measures = np.full((*shape, len(MEASURES)), np.nan)
    pages = set()
    previous = None
    inventory = dict(intervals=0, groups=0, atoms=0)
    for page, spans, ix, y in offers.batches():
        if page not in pages:
            src = Source.make(docs[page], spans, tokens)
            pages.add(page)
            inventory["intervals"] += len(src.first)
            inventory["groups"] += src.words.groups
            inventory["atoms"] += src.words.atoms
            check(src.positions.groups == len(src.first))
        else:
            check(page == previous)
        previous = page
        z, m = src.sweep(y.reshape(-1, len(spans), 2))
        choices[ix] = z.reshape(len(ix), *choices.shape[1:])
        measures[ix] = m.reshape(len(ix), *measures.shape[1:])
        if len(pages) % 200 == 0:
            print("pages", len(pages), "intervals", inventory["intervals"], flush=True)
    check(np.isfinite(measures).all() and (choices >= 0).all())
    first, last = choices[..., 0], choices[..., 1] - 1
    i, j = np.indices((n, len(READERS)))
    for v in (first, last):
        check(
            np.isfinite(
                offers.scores[i[:, :, None, None, None], j[:, :, None, None, None], v, 0]
            ).all()
        )
    check((last >= first).all() and np.max(last - first) < 30)
    check(np.all(choices[:, :, 0:1, 0:1, 0] == choices[:, :, :, :, 0]))
    check(np.array_equal(choices[:, 1:, 0, 0, 0], offers.original))
    inventory["pages"] = len(pages)
    return dict(pages=offers.pages, paid=offers.paid, picks=choices, info=measures), inventory


def run(stage):
    check(stage in (*SPLITS, "pilot"))
    check_seals(
        "PLUM-PLAN",
        "PLUM-CORE",
        "PLUM-READ-CODE",
        "YEW-" + stage.upper(),
        "YEW-CORE",
        "ASH-READ-CODE",
    )
    if stage != "pilot":
        check_seals("PLUM-PILOT")
    if stage == "check":
        check_seals("PLUM-CHOICE")
    HOME.mkdir(exist_ok=True, parents=True)
    state, docs = open_collection(stage)
    work = Offers.load(stage, state, docs)
    print("Selected", len(work.pages), len(np.unique(work.pages)), flush=True)
    start = time.monotonic()
    arrays, inventory = evaluate(work, docs)
    print("Elapsed", time.monotonic() - start, flush=True)
    name = "plum_" + stage + "_reads"
    record = dict(stage=stage, n=len(work.pages), **inventory, **store(file(stage), arrays, False))
    print(record, flush=True)
    write(name, [record])


if __name__ == "__main__":
    run(sys.argv[1])
