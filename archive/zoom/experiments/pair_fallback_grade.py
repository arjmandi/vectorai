"""Verify every early decision against its historical setting, then bind references."""

import sys

import numpy as np

from src.pair_fallback import GROUPS, PANEL, PLAN, POLICY, check_plan, read, save
from src.pair_release import CACHE, FILE, OUT, PRIMARY, emit, require, scores
from src.velocity_store import check_seals

from .pair_release_grade import hotpot, musique
from .pair_release_source import receipts


def grade(k, d, a):
    raw, qs, _ = (hotpot if k == "test" else musique)()
    n = len(qs)
    width, pick, stage = read(k, d, "width pick stage")
    require(np.array_equal(stage[POLICY.index(PRIMARY)], a[k + "_which"]))
    size, targets, pred, common = [np.asarray(z) for z in zip(*raw, strict=True)]
    require(np.array_equal(common, a[k + "_correct"][-1]))
    data = CACHE / "joint-pair-test.npz" if k == "test" else OUT / "musique_prior.npz"
    with np.load(data, allow_pickle=False) as f:
        ids = f["pairs" if k == "test" else "ids"]
    valid = np.arange(4)[None, :] < width[:, None]
    slots = np.where(valid[:, :, None], ids, ids[:, :1])
    y = scores(slots.transpose(1, 0, 2), targets, size).T
    require(np.array_equal(y.max(1), a[k + "_initial"]))
    with np.load(OUT / f"ticket_{k}.npz", allow_pickle=False) as f:
        names = list(f["method"])
        decisions = f["ids"]
        routes = f["stage"]
    rows = []
    require(tuple(names) == tuple(a["methods"]) and decisions.shape == (81, n, 2))
    for j, key in enumerate(POLICY):
        early = stage[j] != 3
        action = ids[np.arange(n), pick[j]]
        labels = y[np.arange(n), pick[j]]
        options = [key] if key.endswith("_safe") else [key, key + "_direct"]
        for sibling in options:
            p = names.index(sibling)
            require(np.array_equal(stage[j], routes[p]))
            require(
                np.array_equal(np.sort(action[early], axis=1), np.sort(decisions[p, early], axis=1))
            )
            require(np.array_equal(labels[early], a[k + "_correct"][p, early]))
            rows.append(
                dict(
                    panel=k,
                    original=sibling,
                    policy=key,
                    n=n,
                    forced=(stage[j] == 0).sum(),
                    lexical=(stage[j] == 1).sum(),
                    small=(stage[j] == 2).sum(),
                    delegated=(stage[j] == 3).sum(),
                    checked=early.sum(),
                )
            )
    require(len(rows) == 75)
    return y, rows


def run(act):
    require(act in ("export", "verify"))
    check_seals(
        "PAIR-RELEASE-SOURCE-CODE",
        "PAIR-RELEASE-PLAN",
        "PAIR-RELEASE-SOURCES",
        "PAIR-RELEASE-GRADE",
        "PAIR-RELEASE-GRADE-CODE",
        "PAIR-FALLBACK-PLAN",
        "PAIR-FALLBACK-READ",
        "PAIR-FALLBACK-READ-CODE",
        "PAIR-FALLBACK-GRADE-CODE",
    )
    if act != "export":
        check_seals("PAIR-FALLBACK-GRADE")
    emit("sources", receipts(), "verify")
    with np.load(PLAN, allow_pickle=False) as f, np.load(FILE, allow_pickle=False) as original:
        d, a = dict(f), dict(original)
    check_plan(d)
    entries, rows = {}, {}
    for k in GROUPS if act == "export" else reversed(GROUPS):
        entries[k], rows[k] = grade(k, d, a)
        print(act, k, len(rows[k]), entries[k].shape, flush=True)
    save(PANEL, entries, act)
    emit("routes", [r for k in GROUPS for r in rows[k]], act)


if __name__ == "__main__":
    run(*sys.argv[1:])
