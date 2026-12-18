"""How many actual source positions must one new observation visit?"""

import sys
from time import perf_counter as clock

import numpy as np

from src.data import OUT
from src.guten import check
from src.hazel import tokenizer
from src.heather import DEPTHS, census, prompts
from src.sumac_data import table
from src.velocity_store import check_seals

from .acacia_features import commit
from .guten_data import catalog, inputs


def panel():
    check_seals("HEATHER-PLAN", "HEATHER-CORE", "HEATHER-CODE", "GUTEN-DATA", "GUTEN-OBSERVATIONS")
    with np.load(OUT / "guten_ranks.npz") as f:
        check(f["methods"][-1] == "all")
        ranks = f["ranks"][:, :, -1]
        ids = f["order"]
    check(ranks.shape == (100, 30, 20))
    for meta, hist, x, b in zip(catalog(), table("guten_capture"), ranks, ids, strict=True):
        check(meta["book"] == hist["book"] == str(b) and meta["input"] == hist["input"])
        yield meta, x


def run(act):
    check(act in ("export", "verify"))
    if act == "verify":
        check_seals("HEATHER-INPUTS")
    t = tokenizer()
    rows = []
    start = clock()
    for i, (meta, x) in enumerate(panel()):
        bank, tasks = prompts(t, inputs(meta), x)
        rows.extend(
            dict(
                part=meta["split"],
                book=meta["book"],
                input=meta["input"],
                **census(bank, tasks, x, k),
            )
            for k in DEPTHS
        )
        if i % 5 == 4:
            print(act, i + 1, rows[-1]["unique"], round(clock() - start, 3), flush=True)
    commit("heather_inputs", rows, act)


if __name__ == "__main__":
    run(*sys.argv[1:])
