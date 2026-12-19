"""Build, verify and discard one exact token panel at a time. No outcomes."""

import sys
from collections import Counter

import numpy as np
from tokenizers import Tokenizer

from src.bluebell import LEVELS
from src.data import CACHE
from src.guten import check
from src.lantana import catalogue, fingerprint, pieces, positions, receipt, relative, samples
from src.lobelia import BACKBONE, origin, panel
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import write
from .lilac_inputs import requests

HOME = CACHE / "lantana"
PARTS = ("dev", "test")


def started(part):
    check(part in PARTS)
    check_seals(
        "LANTANA-PLAN",
        "LANTANA-CORE",
        "LANTANA-INPUT-CODE",
        "LOBELIA-INPUT-CODE",
        "LOBELIA-CORE",
        "LOBELIA-INPUTS",
        "BLUEBELL-VIEWS",
        "BLUEBELL-VIEWS-CODE",
    )
    origin()
    t = Tokenizer.from_file(str(BACKBONE / "tokenizer.json"))
    t.no_padding()
    t.no_truncation()
    p = panel(part)
    rows = requests(part)
    u = catalogue(rows)
    check(len(rows) == len(p.lookup))
    return t, rows, u, p


def compare(d, r):
    check({k: str(v) for k, v in d.items()} == r)


def observe(part):
    t, rows, info, base = started(part)
    _, masks, ptr = info
    data = []
    length = np.zeros(ptr[-1], "i")
    for a, b in pieces(ptr):
        p, ix = samples(t, rows, info, base, a, b)
        data.append(dict(part=part, **receipt(p, ix, a, b)))
        length[ptr[a] : ptr[b]] = p.length
        print(part, a, b, ptr[b], data[-1]["largest"], data[-1]["ordered"][:10], flush=True)
    check((length > 0).all() and (length <= 512).all())
    index = save(HOME / (part + "_inputs.npz"), dict(length=length, masks=masks, ptr=ptr))
    distribution = []
    for i, w in enumerate(LEVELS):
        count = Counter()
        pools = [0, 0, 0, 0]
        for j, c in enumerate(masks[:, i]):
            m = int(c).bit_count()
            count[m] += 1
            q = length[ptr[j] : ptr[j + 1]]
            ind = relative(c)
            if i:
                check(np.isin(relative(masks[j, i - 1]), ind).all())
            cheap = {0, int(c)}
            for k in positions(c):
                cheap.update([1 << k, int(c) ^ (1 << k)])
            pools[0] += len(ind)
            pools[1] += int(q[ind].sum())
            pools[2] += len(cheap)
            pools[3] += int(q[sorted(cheap)].sum())
        distribution.append(
            dict(
                part=part,
                width=w,
                n=len(rows),
                sentences=sum(k * v for k, v in count.items()),
                largest=max(count),
                empty=count[0],
                singleton=count[1],
                two=count[2],
                three_plus=sum(v for k, v in count.items() if k >= 3),
                subsets=pools[0],
                tokens=pools[1],
                small=pools[2],
                small_tokens=pools[3],
                scores=len(np.unique(base.lookup[:, : i + 1])),
                shape=fingerprint(masks[:, i]),
                sha=index,
            )
        )
    check(distribution[-1]["tokens"] == int(length.sum()))
    return data, distribution


def run(cmd):
    check(cmd in ("export", "verify"))
    if cmd == "verify":
        check_seals("LANTANA-INPUTS")
    HOME.mkdir(exist_ok=True, parents=True)
    tables = [[], []]
    for part in PARTS:
        for i, v in enumerate(observe(part)):
            tables[i].extend(v)
    for k, data in zip(("lantana_blocks", "lantana_inputs"), tables, strict=True):
        if cmd == "export":
            write(k, data)
        for d, r in zip(data, table(k), strict=True):
            compare(d, r)
        print(k, cmd, len(data))


if __name__ == "__main__":
    run(*sys.argv[1:])
