"""Separate holding one book record fixed from changing it with an answer key."""

import sys

import numpy as np

from src.data import RESULTS
from src.grid_limit import COARSE, KINDS
from src.grid_limit_read import modes
from src.response_audit import check
from src.velocity_store import check_seals

from .response_io import emit


def fixed(a):
    s, r = np.asarray([k for k, n in modes()]), np.asarray([n for k, n in modes()])
    hit = a["hit"]
    bound = a["bound"]
    check(hit.shape == (406, 4, 2, len(r)) and bound.shape == (406, 4, 2, 2))
    check(tuple(a["families"]) == KINDS)
    for subset, q in (("all", np.ones(len(hit), bool)), ("four", a["hops"] == 4)):
        for t, k in enumerate(KINDS):
            fine = (s == k) & ~np.isin(r, COARSE)
            coarse = (s == k) & ~fine
            for i, w in enumerate(a["writers"]):
                for j, u in enumerate(a["addresses"]):
                    y = hit[q, i, j]
                    b = bound[q, i, j, t]
                    check(np.all(~y[:, fine] | b[:, None]))
                    score = y.sum(0)
                    best = np.argmax(np.where(s == k, score, -1))
                    eligible = y[:, s == k].any(1)
                    union = eligible | b
                    low = score[best]
                    simple = score[r == 0].item()
                    high = max(low, b.sum())
                    check(high >= low and high <= union.sum())
                    yield dict(
                        part=subset,
                        n=len(y),
                        writer=w,
                        address=u,
                        velocity=k,
                        direct=simple,
                        coarse_best=score[coarse].max(),
                        fine_seen=score[fine].max(),
                        fine_upper=b.sum(),
                        fixed_observed=low,
                        witness=r[best],
                        fixed_upper=high,
                        by_question_seen=eligible.sum(),
                        by_question_upper=union.sum(),
                        extra_upper=(b & ~eligible).sum(),
                    )


def run(act):
    check(act in ("export", "verify", "replay"))
    check_seals(
        "GRID-LIMIT-FIXED-CODE",
        "GRID-LIMIT-PANEL",
        "GRID-LIMIT-READ-CODE",
        "GRID-LIMIT-CODE",
        "GRID-LIMIT-RESULTS",
    )
    if act != "export":
        check_seals("GRID-LIMIT-FIXED")
    with np.load(RESULTS / "response_grid_panel.npz", allow_pickle=False) as f:
        out = list(fixed(dict(f)))
    emit("grid_fixed", out, act)
    for k in KINDS:
        a = [r for r in out if r["velocity"] == k and r["part"] == "all"]
        print(
            act,
            k,
            *[
                max(r[col] for r in a)
                for col in (
                    "fixed_observed",
                    "fixed_upper",
                    "by_question_seen",
                    "by_question_upper",
                    "fine_upper",
                )
            ],
        )


if __name__ == "__main__":
    run(*sys.argv[1:])
