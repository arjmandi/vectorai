"""No edit annotations or answers read by the input constructor."""

import sys

import numpy as np
from tokenizers import Tokenizer

from src.guten import check
from src.lilac import SPLITS
from src.lobelia import BACKBONE, origin, path
from src.myrtle_data import Panel, encode
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .bluebell_views import inspect
from .common import write
from .lilac_inputs import requests


def run(cmd):
    check(cmd in ("export", "verify"))
    check_seals(
        "LOBELIA-PLAN",
        "LOBELIA-CORE",
        "LOBELIA-INPUT-CODE",
        "MYRTLE-INPUT-CODE",
        "BLUEBELL-VIEWS",
        "BLUEBELL-VIEWS-CODE",
        "LILAC-INPUTS",
    )
    if cmd == "verify":
        check_seals("LOBELIA-INPUTS")
    origin(fetch=cmd == "export")
    t = Tokenizer.from_file(str(BACKBONE / "tokenizer.json"))
    t.no_padding()
    t.no_truncation()
    results = []
    for part in SPLITS:
        rows = requests(part)
        old = [r for r in table("bluebell_views") if r["part"] == part]
        audit = inspect(part, rows)
        check(old == [{k: str(v) for k, v in x.items()} for x in audit])
        p = Panel(**encode(t, rows))
        check(len(p.ptr) - 1 == audit[0]["distinct"])
        check(np.array_equal(np.add.reduceat(p.ids == 2, p.ptr[:-1]), np.full(len(p.length), 2)))
        check(p.ids.min() > 0 and p.ids.max() < 128100 and (p.ids == 1).sum() == len(p.length))
        check(path(part).exists() or cmd == "export")
        sha = save(path(part), vars(p))
        r = dict(
            part=part,
            n=len(rows),
            sequences=len(p.length),
            maximum=p.length.max(),
            tokens=p.length.sum(),
            requests=p.lookup.size,
            requested_tokens=p.length[p.lookup].sum(),
            signature=audit[0]["signature"],
            sha=sha,
        )
        print(part, r["sequences"], r["maximum"], r["tokens"], flush=True)
        results.append(r)
    if cmd == "export":
        write("lobelia_inputs", results)
    check(table("lobelia_inputs") == [{k: str(v) for k, v in x.items()} for x in results])
    print("verified", cmd)


if __name__ == "__main__":
    run(*sys.argv[1:])
