"""Require exactly the same questions and source locations as both earlier readers."""

import sys

from tokenizers import Tokenizer

from src.guten import check
from src.lilac import SPLITS
from src.myrtle_data import BACKBONE, HOME, Panel, encode, name, origin
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .bluebell_views import inspect
from .common import write
from .lilac_inputs import requests


def run(cmd):
    check(cmd in ("export", "verify"))
    check_seals(
        "MYRTLE-PLAN", "MYRTLE-INPUT-CODE", "BLUEBELL-VIEWS", "BLUEBELL-VIEWS-CODE", "LILAC-INPUTS"
    )
    if cmd == "verify":
        check_seals("MYRTLE-INPUTS")
    origin()
    HOME.mkdir(exist_ok=True)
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
        sha = save(name(part), vars(p))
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
        write("myrtle_inputs", results)
    check(table("myrtle_inputs") == [{k: str(v) for k, v in x.items()} for x in results])
    for part in SPLITS:
        Panel.load(part)
    print("verified", cmd)


if __name__ == "__main__":
    run(*sys.argv[1:])
