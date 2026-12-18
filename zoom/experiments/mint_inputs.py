"""Reconstruct scores from each authorized paid endpoint pair before any terminal tests."""

import sys

import numpy as np

from src import mango, papaya_order, quince
from src.guten import check
from src.mint import HOME, agreements, file, risk, votes
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals
from src.yew_record import reply

from .ash_read import open_collection
from .common import tokens, write
from .papaya_path import system


def run(stage, action):
    check(stage in mango.SPLITS and action in ("export", "verify"))
    check_seals(
        "MINT-PLAN",
        "MINT-CORE",
        "MINT-INPUT-CODE",
        "PAPAYA-PATH-CODE",
        "PAPAYA-ORDER-CODE",
        "MANGO-GRADE-CODE",
        "QUINCE-CORE",
        "YEW-" + stage.upper(),
        "RESCUE-SELECT",
        "RESCUE-FIT",
    )
    if action == "verify":
        check_seals("MINT-" + stage.upper() + "-INPUTS")
    HOME.mkdir(exist_ok=True, parents=True)
    state, docs = open_collection(stage)
    d = mango.reopen(stage)
    q = quince.reopen(stage)
    x = papaya_order.reopen(stage)
    reader, _ = system(stage, q)
    check(np.array_equal(state.ids, d["ids"]))
    replies = [reply(stage, i, state, docs) for i in range(2)]
    out = agreements(d, q, x, replies, docs, tokens)
    posterior = []
    score = []
    rows = []
    for r, v in enumerate(replies):
        u, n, g = risk(v)
        score.append(u)
        posterior.append(votes(reader, v.raw))
        row = dict(
            stage=stage,
            reader=r,
            requests=len(d["ids"]),
            pairs=len(v.answer),
            endpoints=len(v.points),
            checked=n,
            error=g,
            empty=int((np.diagonal(out["agreement"][r], axis1=1, axis2=2) == 0).sum()),
        )
        rows.append(row)
        print(row, flush=True)
    out.update(posterior=np.stack(posterior), reliability=np.stack(score))
    f = file(stage)
    check(f.exists() or action == "export")
    sha = save(f, out)
    body = [dict(r, sha=sha) for r in rows]
    name = "mint_" + stage + "_inputs"
    if action == "export":
        write(name, body)
    check(table(name) == [{k: str(v) for k, v in row.items()} for row in body])
    print("verified", stage, action, sha)


if __name__ == "__main__":
    run(*sys.argv[1:])
