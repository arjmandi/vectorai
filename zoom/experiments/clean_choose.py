"""Tune a single evidence threshold on out-of-fold development responses."""

import json
import sys
import time

import numpy as np
from scipy.special import expit

from experiments.clause_calibrate import inputs
from experiments.clause_inference import write
from experiments.nonempty_select import OUT, base, matrix
from experiments.opinion_select import model
from src.clause_data import ROOT, read
from src.clean_rule import choose_threshold
from src.nonempty_fit import fit, score, training
from src.nonempty_reader import cast
from src.obligation import folds

DEST = ROOT / "output" / "clean"
SELECT = DEST / "threshold.json"


def forecast(b, x):
    return x["prob"], np.repeat(np.where(x["positive"] >= 0.5, 1, 2), np.diff(b.ptr), axis=0)


def learned(b, stage, profile, candidate, f, initial):
    selection = json.loads((OUT / (profile + ".json")).read_bytes())[candidate]
    spec = selection["parameters"]
    if stage == "dev":
        refs = b.marks()
        split = folds(b.text)
        s, e = np.full((2, len(f.flat)), np.nan)
        for group in np.unique(split):
            keep = split == group
            part = training(f, refs.marked, ~keep, spec["code"].startswith("all_"))
            params, info = fit(part, spec["code"])
            chosen = np.repeat(np.repeat(keep, f.topics), np.diff(f.cuts))
            u, k = score(f, params)
            s[chosen] = u[chosen]
            e[chosen] = k[chosen]
        assert np.isfinite(s + e).all()
    elif stage == "test":
        s, e = score(f, spec)
    else:
        raise ValueError(stage)
    fitted = cast(b, f, s, e, selection["name"], initial)
    m = np.repeat(fitted["mentioned"], np.diff(b.ptr), axis=0)
    return fitted, fitted["score"] * m, forecast(b, fitted)[1]


def comparisons(b, stage, part="first"):
    if part == "first":
        for reader in ("lexical", "shared", "early"):
            x = model(reader, stage)
            yield reader, *forecast(b, x), x, None
        first = base(b, "one")
        yield "first", *forecast(b, first), first, None
        profiles = ["one", "early", "two"]
    elif part == "external":
        raw = inputs(b, "external")
        yield "bert", expit(raw.score), np.where(raw.polarity >= 0.0, 1, 2), None, None
        x = model("external", stage)
        yield "bert_fit", *forecast(b, x), x, None
        y = base(b, "paid")
        yield "paid", *forecast(b, y), y, None
        profiles = ["paid"]
    else:
        raise ValueError(part)
    for profile in profiles:
        f = matrix(b, profile)
        start = base(b, profile)
        for kind in (
            ("new", "direct", "ordinary", "independent") if profile == "one" else ("new", "direct")
        ):
            x, prob, polarity = learned(b, stage, profile, kind, f, start)
            yield profile + "_" + kind, prob, polarity, x, x["score"]


def run(stage):
    if stage != "dev":
        raise ValueError("Thresholds chosen only on development")
    b = read(stage)
    refs = b.marks()
    rows = []
    values = {}
    start = time.perf_counter()
    for part in ("first", "external"):
        for name, prob, _, _x, alt in comparisons(b, stage, part):
            t, f1 = choose_threshold(refs.marked, prob)
            values[name] = t
            rows.append(
                dict(
                    name=name,
                    threshold=t,
                    f1=f1,
                    calibrated=alt is not None,
                    positives=int((prob >= t).sum()),
                )
            )
            print(
                name, round(t, 5), round(f1, 5), round(time.perf_counter() - start, 2), flush=True
            )
    write("clean_threshold", rows)
    DEST.mkdir(parents=True, exist_ok=True)
    SELECT.write_text(json.dumps(values, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    run(sys.argv[1])
