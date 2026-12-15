"""Learn nonempty paths and matched controls, with document-level cross fitting."""

import json
import sys
import time

import numpy as np

from experiments.clause_calibrate import inputs
from experiments.clause_inference import write
from experiments.opinion_select import check, model
from src.clause_data import ROOT, read
from src.clause_metric import evaluate
from src.nonempty_features import SOURCES, describe
from src.nonempty_fit import classification, fit, menu, score, training
from src.nonempty_reader import cast, versions
from src.obligation import folds
from src.opinion_law import blend, show
from src.opinion_scores import columns, pairs, point

OUT = ROOT / "output" / "nonempty"
BRANCHES = ("direct", "new", "independent", "conditional", "ordinary")


def base(book, profile):
    plan = check()
    a, b = SOURCES[profile][:2]
    first = blend(book, model(a, book.name), model(b, book.name), **plan["first"])
    if profile == "paid":
        return blend(book, first, model("external", book.name), **plan["paid"])
    return first


def matrix(book, profile):
    return describe(book, {k: inputs(book, k) for k in SOURCES[profile]})


def measure(book, answers, x, mask):
    g = columns(book, answers, mask)
    obs, targets = pairs(answers.tag, x["guess"], g)
    stats = point(obs, targets)
    ref = evaluate(book, answers, x["score"], x["guess"])
    stats.update({k: ref[k] for k in ("map", "p80", "p80all", "c", "e")})
    stats["obj"] = float(np.mean([stats[k] for k in ("map", "p80", "signed")]))
    stats["clipped"] = x.get("clipped", 0)
    return stats


def cross(book, answers, features):
    split = folds(book.text)
    pred = {k: np.full((2, len(features.flat)), np.nan) for k in menu()}
    logs = []
    start = time.perf_counter()
    for hold in np.unique(split):
        test = split == hold
        keep = np.repeat(np.repeat(test, features.topics), np.diff(features.cuts))
        for full in (True, False):
            sample = training(features, answers.marked, ~test, full)
            for k in menu():
                if k.startswith("all_") != full:
                    continue
                t = time.perf_counter()
                spec, info = fit(sample, k)
                a, b = score(features, spec)
                pred[k][0, keep] = a[keep]
                pred[k][1, keep] = b[keep]
                logs.append(dict(model=k, fold=int(hold), seconds=time.perf_counter() - t, **info))
        print("fold", hold, "seconds", round(time.perf_counter() - start, 2), flush=True)
    assert np.isfinite(np.array(list(pred.values()))).all()
    return pred, logs


def run(profile):
    if profile not in SOURCES:
        raise ValueError(profile)
    start = time.perf_counter()
    book = read("dev")
    answers = book.marks()
    features = matrix(book, profile)
    first = base(book, profile)
    pred, track = cross(book, answers, features)
    options = []
    for code, (s, e) in pred.items():
        for name in versions(code):
            x = cast(book, features, s, e, name, first)
            mask = show(book, x)
            entry = measure(book, answers, x, mask)
            options.append(dict(model=code, name=name, kind=classification(code), **entry))
        print(profile, code, round(time.perf_counter() - start, 2), flush=True)
    selection = {}
    fitted = {}
    for kind in BRANCHES:
        use = [
            r
            for r in options
            if r["kind"] == kind or (kind == "new" and r["kind"] in ("conditional", "independent"))
        ]
        best = min(use, key=lambda q: (-q["obj"], q["name"]))
        name, code = best["name"], best["model"]
        print(
            "selected",
            profile,
            kind,
            name,
            *[round(best[k], 5) for k in ("obj", "map", "p80", "signed")],
            flush=True,
        )
        if code not in fitted:
            sample = training(
                features, answers.marked, np.ones(len(book), bool), code.startswith("all_")
            )
            t = time.perf_counter()
            spec, info = fit(sample, code)
            track.append(dict(model=code, fold=-1, seconds=time.perf_counter() - t, **info))
            fitted[code] = spec
        selection[kind] = dict(name=name, parameters=fitted[code])
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / (profile + ".json")).write_text(
        json.dumps(selection, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    write("nonempty_choice_" + profile, options)
    write("nonempty_fit_" + profile, track)
    print("done", profile, round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        run(key)
