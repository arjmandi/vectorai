"""Development-only timing decisions for sparse relationship queries."""

import json
import sys
import time
from dataclasses import asdict, replace
from itertools import product

import numpy as np
import pandas as pd

from src.origin_box import observed
from src.origin_edges import Batch, kernel
from src.origin_features import Material
from src.origin_law import evaluate
from src.origin_service import Schedule, batch_predict, execute

from .common import write
from .origin_choice import COSTS
from .origin_eval import methods, safe_load
from .origin_fit import Book, path, pretrained

STEPS = {
    "one": (1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
    "jump": (1, 4, 16, 64, 256, 512),
    "two": (2, 8, 32, 128, 512),
    "four": (4, 16, 64, 256, 512),
    "all": (512,),
}


def resources(j):
    t = time.perf_counter()
    book = Book(j)
    a = time.perf_counter()
    bank = kernel(book.bank, book.words, book.d)
    b = time.perf_counter()
    return book, bank, dict(load=a - t, edge_index=b - a, n=book.n)


def parity():
    models = pretrained(("link", "later", "independent"))
    rules = methods()
    base = rules["policy"]
    out = []
    for j in (16, 18, 22):
        book, bank, _ = resources(j)
        idx = np.arange(4)
        req = [book.sample(i, 512) for i in idx]
        b = Batch(req)
        q, i, t = np.indices((4, 32, 512)).reshape(3, -1)
        edge = b.design(bank, q, i, t)
        ref = np.stack([Material.from_request(r).inputs(np.arange(32)) for r in req]).reshape(
            -1, 152
        )
        delta = np.abs(edge - ref)
        y = batch_predict(models["link"], edge, Schedule())
        with np.load(path(j)) as v:
            diff = np.abs(y - v["link"][idx].ravel())
        print(j, delta.max(), diff.max(), flush=True)
        assert not diff.any()
        x = safe_load(j)
        for k in (2, 16, 32, 512):
            spec = replace(base, depth=k)
            expected = observed(evaluate(x, spec)[idx], b.cost) if k <= 32 else None
            initial = None
            for kind in ("bulk", "sparse", "full", "rectangle") if k < 512 else ("sparse", "bulk"):
                c, u, text = execute(book, models, bank, idx, spec, kind, Schedule())
                if expected is None:
                    expected = u.show
                if initial is None:
                    initial = text
                np.testing.assert_array_equal(expected, u.show)
                assert text == initial
                out.append(
                    dict(
                        book=j,
                        n=len(idx),
                        depth=k,
                        kind=kind,
                        inputs=len(edge),
                        feature_max=delta.max(),
                        feature_diff=(delta > 0).sum(),
                        score_max=diff.max(),
                        score_diff=(diff > 0).sum(),
                        **c,
                    )
                )
        print(j, out[-1]["total"], flush=True)
    write("origin_parity", out)


def measure(models, book, bank, indices, spec, kind, schedule):
    stats = []
    seen = []
    for base in range(0, len(indices), schedule.batch):
        batch = indices[base : base + schedule.batch]
        state, a, _ = execute(book, models, bank, batch, spec, kind, schedule)
        stats.append(state)
        seen.append(a.show)
    return dict(pd.DataFrame(stats).sum()), np.concatenate(seen)


def tune():
    models = pretrained(("link", "later", "independent"))
    spec = methods()["policy"]
    report = []
    for j in (17, 19, 21):
        book, bank, _ = resources(j)
        loc = np.arange(16)
        ref = measure(models, book, bank, loc, spec, "bulk", Schedule())[1]
        cases = list(product((4, 8, 16), (8192, 32768), ("bulk", "full", "rectangle", "sparse")))
        np.random.default_rng(591 + j).shuffle(cases)
        for b, k, kind in cases:
            c, show = measure(models, book, bank, loc, spec, kind, Schedule(b, k))
            np.testing.assert_array_equal(ref, show)
            report.append(dict(book=j, n=len(loc), batch=b, block=k, kind=kind, **c))
        print("schedule", j, len(cases), flush=True)
    write("origin_schedule", report)
    x = pd.DataFrame(report)
    grouped = x.groupby(["batch", "block", "kind"]).total.sum().unstack()
    schedule = (grouped[["bulk", "full", "rectangle"]].min(axis=1) + grouped["sparse"]).idxmin()
    base = Schedule(*map(int, schedule))
    print("chosen", base, flush=True)
    grid = []
    for j in (16, 18, 20, 22):
        book, bank, _ = resources(j)
        loc = np.arange(8)
        for k in (16, 512):
            s = replace(spec, depth=k)
            ref = measure(models, book, bank, loc, s, "bulk", base)[1] if k == 16 else None
            cases = list(STEPS) if k == 16 else [p for p in STEPS if p != "all"]
            np.random.default_rng(j * 100 + k).shuffle(cases)
            for name in cases:
                schedule = replace(base, waves=STEPS[name])
                c, show = measure(models, book, bank, loc, s, "sparse", schedule)
                if ref is None:
                    ref = show
                np.testing.assert_array_equal(ref, show)
                grid.append(dict(book=j, depth=k, n=len(loc), name=name, **c))
        print("waves", j, flush=True)
    write("origin_schedules", grid)
    choice = {}
    for k in (16, 512):
        data = pd.DataFrame([a for a in grid if a["depth"] == k])
        choice[str(k)] = str(data.groupby("name").total.sum().idxmin())
    small = grouped.loc[(base.batch, base.block), ["bulk", "full", "rectangle"]].idxmin()
    other = []
    for j in (17, 21):
        book, bank, _ = resources(j)
        s = replace(spec, depth=512)
        loc = np.arange(3)
        ref = None
        for kind in ("bulk", "full"):
            c, show = measure(models, book, bank, loc, s, kind, base)
            if ref is None:
                ref = show
            np.testing.assert_array_equal(ref, show)
            other.append(dict(book=j, n=len(loc), kind=kind, **c))
    write("origin_large_schedule", other)
    large = pd.DataFrame(other).groupby("kind").total.sum().idxmin()
    chosen = dict(schedule=asdict(base), exhaustive={"16": small, "512": large}, sparse=choice)
    print(chosen, flush=True)
    COSTS.write_text(json.dumps(chosen, indent=2) + "\n")


if __name__ == "__main__":
    for job in sys.argv[1:]:
        {"parity": parity, "tune": tune}[job]()
