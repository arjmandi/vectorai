"""Recreate each request in isolation. Record all words and each link to earlier trials."""

import sys

from tokenizers import Tokenizer

from src.guten import check
from src.jonquil import DISPLAYS, HOME, PARTS, encode, menu, path
from src.lilac import signature
from src.myrtle_data import BACKBONE, Panel, origin
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .catnip_views import restore
from .common import write
from .lilac_inputs import requests


def run(part, action):
    check(part in PARTS and action in ("export", "verify"))
    check_seals(
        "JONQUIL-PLAN",
        "JONQUIL-CORE",
        "JONQUIL-INPUT-CODE",
        "CATNIP-SCREENS",
        "CATNIP-DISPLAY-CODE",
        "MYRTLE-INPUTS",
        "MYRTLE-INPUT-CODE",
        "LILAC-INPUTS",
        "LILAC-INPUT-CODE",
    )
    if action == "verify":
        check_seals("JONQUIL-" + part.upper() + "-INPUTS")
    origin()
    HOME.mkdir(exist_ok=True)
    t = Tokenizer.from_file(str(BACKBONE / "tokenizer.json"))
    t.no_padding()
    t.no_truncation()
    p = Panel.load(part)
    q = requests(part)
    codes = restore(part)[:, menu()]
    d = encode(t, q, codes, p)
    f = path(part)
    check(action == "export" or f.exists())
    sha = save(f, d)
    n = len(p.length)
    lookup = d["lookup"]
    row = dict(
        part=part,
        questions=len(q),
        views=lookup.size,
        old=n,
        new=len(d["ptr"]) - 1,
        additional=len(d["ids"]),
        maximum=int(d["used"].max()),
        signature=signature(q),
        sha=sha,
    )
    detail = []
    for j, key in enumerate(DISPLAYS):
        for i, width in enumerate((0, 48, 112, 224)):
            loc = lookup[:, j, i]
            seen = (lookup[:, j, :i] == loc[:, None]).any(axis=1)
            tokens = d["used"][:, j, i]
            detail.append(
                dict(
                    part=part,
                    display=key,
                    width=width,
                    n=len(q),
                    words=int(d["words"][:, j, i].sum()),
                    tokens=int(tokens.sum()),
                    calls=len(q),
                    retained_calls=int((~seen).sum()),
                    retained_tokens=int(tokens[~seen].sum()),
                    unchanged=int((loc == lookup[:, 0, i]).sum()),
                    same_as_earlier_input=int((loc < n).sum()),
                    different=int((loc >= n).sum()),
                )
            )
    for tag, items in (("inputs", [row]), ("calls", detail)):
        k = "jonquil_" + part + "_" + tag
        if action == "export":
            write(k, items)
        check(table(k) == [{u: str(v) for u, v in r.items()} for r in items])
    print("verified", part, action, n, row["new"], row["additional"], sha, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
