"""Calibrate on held development passages. Freeze every decision before evaluation."""

import sys
from time import perf_counter as clock

import numpy as np

from src.guten import check
from src.lavender_fit import FOLDS, Supervision, folds
from src.palmetto import untrained
from src.palmetto_options import COLUMNS, MENU, chosen, selection
from src.palmetto_solve import models
from src.sumac_data import table
from src.tamarind import fingerprint
from src.tulip import digest, save
from src.velocity_store import check_seals

from .lilac_inputs import dataset
from .palmetto_inputs import HOME, commit, fixed, stream


def path(part):
    check(part in ("dev", "test"))
    return HOME / (part + ".npz")


def key(part):
    return "palmetto_" + part


def source(part):
    signals = stream(part)
    old = [x["source"] for x in table("palmetto_inputs") if x["part"] == part]
    check(old == [fingerprint(*signals)] * 2)
    return signals


def opened(part):
    check_seals("PALMETTO-" + part.upper() + "-VOTES")
    (r,) = table(key(part) + "_votes")
    check(digest(path(part)) == r["sha"])
    with np.load(path(part)) as f:
        out = dict(f)
    votes, focus = out["votes"], out["focus"]
    check(votes.shape == (int(r["n"]), 4, len(MENU)) and votes.min() >= 0 and votes.max() < 3)
    check(int(r["models"]) == len(MENU) and np.isfinite(out["scores"]).all())
    check(fingerprint(votes) == r["decisions"] and len(focus) == int(r["selected"]))
    check(out["scores"].shape == (*votes.shape[:2], len(focus), 3))
    if len(focus):
        check(np.array_equal(out["scores"].argmax(-1), votes[:, :, focus]))
        check(fingerprint(focus, out["scores"]) == r["values"])
    else:
        check(part == "dev" and r["values"] == "none")
    return out


def decisions(act):
    fixed()
    check_seals("PALMETTO-DEV-VOTES")
    raw = dataset("dev")
    items, selected = selection(raw, opened("dev")["votes"])
    chosen(selected)
    commit("palmetto_dev_scores", items, act)
    commit("palmetto_choice", selected, act)
    for r in selected:
        print(r["group"], r["name"], r["short"], r["middle"], r["long"])


def run(part, act):
    check(part in ("dev", "test") and act in ("export", "verify"))
    fixed()
    check_seals("PALMETTO-INPUTS", "PALMETTO-FIT-CORE", "PALMETTO-FIT-CODE")
    raw = dataset("dev")
    train = source("dev")
    query = train if part == "dev" else source(part)
    focus = []
    if part == "test":
        check_seals("PALMETTO-CHOSEN")
        decisions("verify")
        choice = chosen(table("palmetto_choice"))
        focus = sorted(set(choice.values()))
    kept = {i: j for j, i in enumerate(focus)}
    scores, words = query
    n = len(scores)
    votes = np.full((n, 4, len(MENU)), -1, "i1")
    top = np.full((n, 4, len(focus), 3), np.nan)
    evidence = np.zeros(n, bool)
    offsets = folds(raw)
    runs = []
    start = clock()
    simple = untrained(scores)
    first = len(COLUMNS)
    votes[:, :, :first] = simple.argmax(-1)
    for i in range(first):
        if i in kept:
            top[:, :, kept[i]] = simple[:, :, i]
    for fold in range(FOLDS) if part == "dev" else (-1,):
        training = offsets != fold
        target = np.flatnonzero(~training) if part == "dev" else np.arange(n)
        check(not evidence[target].any())
        if part == "dev":
            check(not training[target].any())
        supervised = Supervision.make([r for r, use in zip(raw, training, strict=True) if use])
        inside = tuple(a[training] for a in train)
        outside = tuple(a[target] for a in query)
        before = clock()
        repeat = np.diff(outside[1], axis=1) == 0
        count = 0
        for i, (s, pred, row) in enumerate(models(inside, supervised, outside), start=first):
            check(s == MENU[i] and row["name"] == s.tag)
            check(pred.shape == (len(target), 4, 3) and np.isfinite(pred).all())
            # Repeated observations must give identical decisions. Measure any roundoff.
            drift = float(np.abs(np.diff(pred, axis=1)[repeat]).max(initial=0.0))
            check(drift < 1.0e-8 and not np.diff(pred.argmax(-1), axis=1)[repeat].any())
            hit = pred.argmax(-1)
            votes[target, :, i] = hit
            if i in kept:
                top[target, :, kept[i]] = pred
            now = clock()
            runs.append(
                dict(
                    part=part,
                    fold=fold,
                    index=i,
                    n=int(training.sum()),
                    queries=len(target),
                    **row,
                    drift=drift,
                    decisions=fingerprint(hit),
                    seconds=now - before,
                )
            )
            count += 1
            if count % 15 == 0 or i == len(MENU) - 1:
                print(part, fold, count, s.tag, round(now - start, 3), flush=True)
            before = now
        check(count == len(MENU) - first)
        evidence[target] = True
    check((votes >= 0).all() and (votes < 3).all() and evidence.all() and np.isfinite(top).all())
    check(not np.diff(votes, axis=1)[np.diff(words, axis=1) == 0].any())
    ids = np.asarray(focus, "i")
    check(np.array_equal(top.argmax(-1), votes[:, :, ids]))
    elapsed = clock() - start
    HOME.mkdir(exist_ok=True, parents=True)
    check(act == "export" or path(part).exists())
    sha = save(path(part), dict(votes=votes, focus=ids, scores=top))
    summary = dict(
        part=part,
        n=n,
        models=len(MENU),
        fits=len(runs),
        selected=len(focus),
        capped=sum(r["steps"] == 300 for r in runs),
        failures=sum(not r["success"] for r in runs),
        source=fingerprint(*query),
        decisions=fingerprint(votes),
        values=fingerprint(ids, top) if len(ids) else "none",
        sha=sha,
        bytes=path(part).stat().st_size,
        seconds=elapsed,
    )
    commit(key(part) + "_fits", runs, act)
    commit(key(part) + "_votes", [summary], act)


if __name__ == "__main__":
    part, act = sys.argv[1:]
    if part == "choose":
        decisions(act)
    else:
        run(part, act)
