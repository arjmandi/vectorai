"""Rebuild the book archive, decode every evaluated view and time unseen word limits."""

import argparse
import json
import random
import zlib
from time import perf_counter as clock

import numpy as np

from src.atlas import Atlas
from src.story_compile import Compiler

from .common import write
from .story_data import HOME, ids
from .story_select import LIMITS


def verify(split, bid, item):
    src = HOME / f"{split}-{bid}-views.json"
    material = json.loads(src.read_bytes())
    branches = [0] + [j for j, s in enumerate(item.sections, 1) if s[-1]]
    checks = 0
    for order, label in [("arranged", "arranged"), ("price", "order")]:
        for chapter, record in zip(branches, material[label], strict=True):
            for cap, target in zip(LIMITS["chapter" if chapter else "book"], record, strict=True):
                x = item.open(int(cap), chapter, order=order)
                y = " ".join(v["text"] for v in x["excerpts"])
                assert y == target and len(y.split()) == x["words"]
                checks += 1
        assert item.open(sum(item.cost), order=order)["excerpts"][0]["text"] == item.text
    return checks


def live(split, n, unique=False):
    t = clock()
    model = Compiler()
    init = clock() - t
    shelf = {}
    stats = []
    bids = ids(split)
    for i, bid in enumerate(bids):
        raw = json.loads((HOME / f"{split}-{bid}.source").read_bytes())
        meta = {}
        t = clock()
        doc = model.encode(raw["text"], raw["chapters"], raw["title"], meta)
        t1 = clock()
        pack = doc.pack()
        t2 = clock()
        other = Atlas.unpack(pack)
        t3 = clock()
        for chapter in range(len(doc.bounds)):
            other.index(chapter, "arranged")
        ready = clock()
        shelf[bid] = other
        with np.load(HOME / f"{split}-{bid}-forecast.npz") as file:
            difference = abs(meta.pop("forecast") - file["flow"]).max()
            assert difference <= 1e-10
        num = verify(split, bid, other)
        text = raw["text"].encode()
        stats.append(
            dict(
                book=bid,
                sentences=len(doc.cost),
                words=sum(doc.cost),
                bytes=len(text),
                zlib=len(zlib.compress(text, 9)),
                archive=len(pack),
                write=t1 - t,
                pack=t2 - t1,
                load=t3 - t2,
                index=ready - t3,
                views_verified=num,
                error=difference,
                **meta,
            )
        )
        print(i, bid, num, sum(doc.cost), round(ready - t, 3), flush=True)
    file = ("atlas_distinct_" if unique else "atlas_") + split
    write(file + "_books", stats)
    rng = random.Random(52917)
    cases = []
    seen = set()
    if unique and n > 10000:
        raise ValueError("Distinct profile is defined for at most 10,000 requests")
    while len(cases) < n:
        bid = rng.choice(bids)
        doc = shelf[bid]
        if rng.random() < 0.5:
            request = (bid, rng.randint(80, 2048), 0, None)
        else:
            c = rng.choice(range(1, len(doc.bounds)))
            limit = rng.randint(40, 512)
            prior = rng.randint(80, 2048) if rng.random() < 0.5 else None
            request = (bid, limit, c, prior)
        if unique and request in seen:
            continue
        seen.add(request)
        cases.append(request)
    totals = []
    for method in ["arranged", "price"]:
        for repeat in range(3):
            service = []
            words = overrun = 0
            elapsed = clock()
            for bid, limit, c, prior in cases:
                start = clock()
                z = shelf[bid].open(limit, c, prior, method)
                service.append(clock() - start)
                words += z["words"]
                overrun += z["overrun"]
            dur = clock() - elapsed
            totals.append(
                dict(
                    method=method,
                    repeat=repeat,
                    requests=n,
                    distinct=len(set(cases)),
                    seconds=dur,
                    median_us=np.median(service) * 1e6,
                    p95_us=np.quantile(service, 0.95) * 1e6,
                    words=words,
                    overrun=overrun,
                    setup=init,
                    shared_bytes=model.bytes,
                )
            )
    write(file + "_serve", totals)
    checks = []
    for bid, limit, c, prior in cases:
        d = shelf[bid]
        v = d.open(limit, c, prior)
        assert v["words"] == sum(len(x["text"].split()) for x in v["excerpts"])
        assert all(x["text"] == d.text[x["start"] : x["end"]] for x in v["excerpts"])
        if prior is not None:
            a, b = d.bounds[c]
            parent = d.open(prior)
            old = {j for j in parent["sentences"] if a <= j < b}
            current = set(d.open(limit, c)["sentences"])
            assert old <= current or current <= old
            assert old | current == set(v["sentences"])
            assert v["overrun"] == max(0, sum(d.cost[j] for j in old) - limit)
            checks.append(v["overrun"])
    write(
        file + "_pinned",
        [
            dict(
                n=len(checks),
                nonzero=sum(x > 0 for x in checks),
                total=sum(checks),
                peak=max(checks, default=0),
            )
        ],
    )
    print(totals, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("val", "test"))
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--distinct", action="store_true")
    args = p.parse_args()
    live(args.split, args.n, args.distinct)
