"""Calibrate on held development passages. Freeze every decision before evaluation."""

import sys
from time import perf_counter as clock

import numpy as np

from src.guten import check
from src.lantana_options import MENU, ORDER, chosen, selection
from src.lantana_solve import Evidence, models
from src.lavender_fit import FOLDS, Supervision, folds
from src.sumac_data import table
from src.tamarind import fingerprint
from src.tulip import digest, save
from src.velocity_store import check_seals

from .lantana_field import create
from .lantana_inputs import HOME
from .lilac_inputs import dataset
from .palmetto_fit import source as earlier
from .palmetto_inputs import commit


def fixed():
    check_seals(
        "LANTANA-PLAN",
        "LANTANA-FIT-PLAN",
        "LANTANA-GRADE-PLAN",
        "LANTANA-FIT-CORE",
        "LANTANA-FIT-CODE",
        "LANTANA-COST",
        "PALMETTO-INPUTS",
        "PALMETTO-FIT-CODE",
        "PALMETTO-CORE",
        "PALMETTO-INPUT-CODE",
        "PALMETTO-FIT-CORE",
    )


def path(part):
    check(part in ("dev", "test"))
    return HOME / (part + ".npz")


def key(part):
    return "lantana_" + part


def source(part):
    scores, words = earlier(part)
    sizes, field = create(part, "verify")
    e = Evidence(scores, words, sizes, field)
    e.audit()
    return e


def opened(part):
    check_seals("LANTANA-" + part.upper() + "-VOTES")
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
    check_seals("LANTANA-DEV-VOTES")
    raw = dataset("dev")
    items, selected = selection(raw, opened("dev")["votes"])
    chosen(selected)
    commit("lantana_dev_scores", items, act)
    commit("lantana_choice", selected, act)
    for r in selected:
        print(r["group"], r["name"], r["short"], r["middle"], r["long"])


def run(part, act):
    check(part in ("dev", "test") and act in ("export", "verify"))
    fixed()
    check_seals("LANTANA-INPUTS", "LANTANA-FIT-CORE", "LANTANA-FIT-CODE")
    raw = dataset("dev")
    train = source("dev")
    query = train if part == "dev" else source(part)
    focus = []
    if part == "test":
        check_seals("LANTANA-CHOSEN")
        decisions("verify")
        choice = chosen(table("lantana_choice"))
        focus = sorted(set(choice.values()))
    kept = {i: j for j, i in enumerate(focus)}
    scores, words = query.scores, query.words
    n = len(scores)
    votes = np.full((n, 4, len(MENU)), -1, "i1")
    top = np.full((n, 4, len(focus), 3), np.nan)
    evidence = np.zeros(n, bool)
    offsets = folds(raw)
    runs = []
    start = clock()
    for fold in range(FOLDS) if part == "dev" else (-1,):
        training = offsets != fold
        target = np.flatnonzero(~training) if part == "dev" else np.arange(n)
        check(not evidence[target].any())
        if part == "dev":
            check(not training[target].any())
        supervised = Supervision.make([r for r, use in zip(raw, training, strict=True) if use])
        before = clock()
        repeat = np.diff(words[target], axis=1) == 0
        count = 0
        seen = set()
        for s, pred, row in models(train, training, supervised, query, target):
            i = ORDER[s]
            check(i not in seen)
            seen.add(i)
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
        check(count == len(MENU))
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
        fits=sum(1 - r["substitution"] for r in runs),
        forecasts=len(runs),
        selected=len(focus),
        capped=sum(r["steps"] == 300 for r in runs if not r["substitution"]),
        failures=sum(not r["success"] for r in runs if not r["substitution"]),
        source=fingerprint(
            scores, words, query.sizes, *(query.field[k] for k in sorted(query.field))
        ),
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
