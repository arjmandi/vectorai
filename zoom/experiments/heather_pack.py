"""Seal prompt tensors for the fitting pilot and any registered source depth."""

import sys

import numpy as np

from src.guten import check
from src.hazel import tokenizer
from src.heather import DEPTHS, prompts, tokens
from src.heather_bank import HOME, Bundle, bundle, file
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .acacia_features import commit
from .guten_data import inputs
from .heather_inputs import panel


def run(stage, depth, act):
    depth = int(depth)
    check(stage in ("pilot", "train", "val", "test") and depth in DEPTHS)
    check(act in ("export", "verify") and (stage != "pilot" or depth == 5))
    check_seals("HEATHER-PILOT-PLAN", "HEATHER-INPUTS", "HEATHER-BANK-CORE", "HEATHER-BANK-CODE")
    if stage != "pilot":
        check_seals("HEATHER-READ-PLAN")
    key = "HEATHER-" + stage.upper() + "-PACK"
    if act == "verify":
        check_seals(key)
    HOME.mkdir(exist_ok=True)
    t = tokenizer()
    ending = tokens(t, "\nAnswer:")
    saved = [r for r in table("heather_inputs") if int(r["depth"]) == depth]
    rows = []
    for (m, x), ref in zip(panel(), saved, strict=True):
        check(m["book"] == ref["book"] and m["input"] == ref["input"])
        if m["split"] != ("train" if stage == "pilot" else stage) or (stage == "pilot" and rows):
            continue
        take = x[:, :depth]
        book = inputs(m)
        bank, tasks = prompts(t, book, take)
        entry = bundle(take, bank, tasks, ending).verify(ref["sha"])
        f = file(m["book"], depth)
        check(f.exists() or act == "export")
        h = save(f, vars(entry))
        with np.load(f) as z:
            frozen = Bundle(**z).verify(ref["sha"])
        check(np.array_equal(frozen.ending, ending))
        rows.append(
            dict(
                part=stage,
                book=m["book"],
                depth=depth,
                input=m["input"],
                queries=len(take),
                unique=len(bank),
                question_tokens=len(entry.requests),
                answer_tokens=len(ending),
                prefix=len(entry.inputs),
                words=sum(v.count for v in bank.values()),
                seed=ref["sha"],
                sha=h,
                bytes=f.stat().st_size,
            )
        )
    check(len(rows) == dict(pilot=1, train=24, val=16, test=60)[stage])
    commit("heather_" + stage + "_pack", rows, act)


if __name__ == "__main__":
    run(*sys.argv[1:])
