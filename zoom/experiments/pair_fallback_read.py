"""Reproduce the two proposal stages before granting access to answers."""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier

from src.pair_fallback import BOOK, GROUPS, PLAN, POLICY, check_plan, knots, save, walk
from src.pair_release import CACHE, OUT, ROOT, emit, require
from src.ticket import Screen, proposal
from src.velocity_store import check_seals

MODEL = ROOT / "output"
OPENED = (
    CACHE / "joint-pair-test.npz",
    CACHE / "pair-model-test-fit.npy",
    OUT / "musique_prior.npz",
    OUT / "musique_scores.npz",
)


def guard(allowed):
    def validate(event, args):
        if event == "open" and not isinstance(args[0], int):
            p = Path(os.fsdecode(args[0])).resolve()
            if p.is_relative_to(CACHE) or p.is_relative_to(OUT):
                require(p in allowed, "Unexpected input", p)

    sys.addaudithook(validate)


def inputs(k):
    if k == "test":
        with np.load(OPENED[0], allow_pickle=False) as f:
            a, w = f["prior"].astype(float), f["lengths"]
        b = np.load(OPENED[1], allow_pickle=False).astype(float)
    else:
        with (
            np.load(OPENED[2], allow_pickle=False) as f,
            np.load(OPENED[3], allow_pickle=False) as g,
        ):
            a = f["prior"].astype(float)
            w = np.full(len(a), 4)
            b = g["small"].astype(float)
    return a, b, w


def route(k, nets, setting, reverse):
    prior, tiny, width = inputs(k)
    require(width.dtype.kind in "iu")
    results = knots(prior, tiny, width, reverse)
    valid = np.arange(4)[None, :] < width[:, None]
    # Compare exact-rational and implemented score addition at weight one.
    fixed = np.where(valid, prior + tiny, -np.inf).argmax(1)
    require(np.array_equal(fixed, results["at_one"]))
    results.update(width=width.astype("u1"))
    paths = {}
    rows = np.flatnonzero(width > 1)
    if reverse:
        rows = rows[::-1]
    for family in BOOK:
        offers = []
        for t in (None, tiny):
            opt, conf = proposal(
                family, nets, prior[rows], width[rows], None if t is None else t[rows]
            )
            pick = np.zeros(len(width), "u1")
            risk = np.full(len(width), np.inf)
            pick[rows] = opt
            risk[rows] = conf
            offers.append((pick, risk))
        require((offers[0][0] == 0).all() and np.array_equal(offers[1][0], fixed))
        for name in POLICY:
            cfg = setting[name]
            if cfg.family != family:
                continue
            if not name.endswith("_safe"):
                require(cfg.threshold == setting[name + "_direct"].threshold)
            paths[name] = walk(cfg.threshold, *offers, width)
    results["stage"] = np.stack([paths[name][0] for name in POLICY])
    results["pick"] = np.stack([paths[name][1] for name in POLICY])
    return results


def run(act):
    require(act in ("export", "verify"))
    check_seals(
        "TICKET",
        "TICKET_CHOICE",
        "PAIR-FALLBACK-PLAN",
        "PAIR-FALLBACK-READ-CODE",
        "PAIR-RELEASE-SOURCE-CODE",
    )
    if act != "export":
        check_seals("PAIR-FALLBACK-READ")
    nets = [CatBoostClassifier().load_model(str(MODEL / f"ticket_{i}.cbm")) for i in (0, 1)]
    settings = {k: Screen(**v) for k, v in json.loads((MODEL / "ticket.json").read_bytes()).items()}
    require(len(settings) == 75)
    data = {"policy": np.array(POLICY)}
    allowed = set(OPENED)
    guard(allowed)
    for k in GROUPS if act == "export" else reversed(GROUPS):
        v = route(k, nets, settings, act == "verify")
        print(act, k, len(v["knots"]), len(v["events"]), flush=True)
        data.update({k + "_" + field: x for field, x in v.items()})
    check_plan(data)
    allowed.update((PLAN, OUT / "pair_release_proposals.csv"))
    save(PLAN, data, act)
    emit(
        "proposals",
        [
            dict(
                file=p.name,
                size=p.stat().st_size,
                sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            )
            for p in OPENED
        ],
        act,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
