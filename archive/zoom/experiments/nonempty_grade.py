"""Grade the locked path laws with whole-document uncertainty on the composite."""

import json
import sys
import time

import numpy as np

from experiments.clause_inference import write
from experiments.nonempty_select import OUT, base, matrix, measure
from src.clause_data import read
from src.clause_metric import classify, pr
from src.clause_sampling import estimate
from src.nonempty_features import SOURCES
from src.nonempty_fit import score
from src.nonempty_reader import cast, independent, post
from src.opinion_law import show
from src.opinion_scores import columns, pairs


def evaluations(book, f, spec, first):
    yield "first", "first", first, 0.0
    t = time.perf_counter()
    adjusted = {**first, "score": post(book, first["prob"], first["p"])}
    yield "adjusted", "first", adjusted, time.perf_counter() - t
    for key in ("direct", "new", "independent", "conditional", "ordinary"):
        selected = spec[key]
        t = time.perf_counter()
        h, k = score(f, selected["parameters"])
        x = cast(book, f, h, k, selected["name"], first)
        elapsed = time.perf_counter() - t
        yield key, selected["name"], x, elapsed
        if key in ("direct", "new"):
            yield key + "_off", selected["name"], independent(x), elapsed


def estimates(book, answers, x, mask, draw):
    out = estimate(book, answers, x["score"], x["guess"], draw)
    obs, which = pairs(answers.tag, x["guess"], columns(book, answers, mask))
    for k, j in which.items():
        total = draw @ j.sum(1)
        out[k] = np.where(total > 0, (draw @ (j * obs[k]).sum(1)) / np.maximum(total, 1), np.nan)
    out["obj"] = (out["map"] + out["p80"] + out["signed"]) / 3.0
    return out


def differences(profile, table, boot):
    a = table["new"]
    for name, q in table.items():
        if name == "new":
            continue
        family = profile == "one" and name in ("first", "direct")
        for key in boot["new"]:
            d = boot["new"][key] - boot[name][key]
            valid = np.isfinite(d)
            if not valid.any():
                continue
            primary = family and key == "obj"
            alpha = 0.0125 if primary else 0.025
            low, high = np.quantile(d[valid], [alpha, 1 - alpha])
            yield dict(
                profile=profile,
                comparison=name,
                metric=key,
                primary=int(primary),
                level=1 - 2 * alpha,
                draws=valid.sum(),
                new=a[key],
                ref=q[key],
                delta=a[key] - q[key],
                low=low,
                high=high,
            )


def level_stats(book, answers, x, mask, *, original=False):
    g = columns(book, answers, mask)
    mentioned = answers.tag != 0
    m = np.repeat(x["mentioned"], np.diff(book.ptr), axis=0)
    # The first comparator supplied a ranking logit, not a conditional probability.
    conditional = post(book, x["prob"], x["p"]) if original else x["score"]
    if not ((conditional >= 0) & (conditional <= 1)).all():
        raise ValueError("A probability is required for the extra joint metric")
    joint = pr(answers.marked.ravel(), (conditional * m).ravel())[1]
    stats = measure(book, answers, x, mask)
    stats["joint_p80all"] = joint
    stats["acc"] = stats["accuracy"]
    stats["n"] = classify(answers.tag, x["guess"])["n"]
    stats["mean"] = np.mean([stats[k] for k in ("map", "p80", "acc", "e", "c")])
    stats["mentioned"] = int(mentioned.sum())
    stats["single_count"] = int((g["required"] == 1).sum())
    stats["many_count"] = int((g["required"] >= 2).sum())
    stats["cue_count"] = int(g["cue"].sum())
    stats["contradiction_count"] = int((answers.tag == 2).sum())
    return stats


def run(key):
    if key not in SOURCES:
        raise ValueError(key)
    stage = "test"
    spec = json.loads((OUT / (key + ".json")).read_bytes())
    book = read(stage)
    t = time.perf_counter()
    first = base(book, key)
    first_s = time.perf_counter() - t
    t = time.perf_counter()
    f = matrix(book, key)
    feature_s = time.perf_counter() - t
    candidates = {}
    for name, model, x, decode_s in evaluations(book, f, spec, first):
        t = time.perf_counter()
        mask = show(book, x)
        show_s = time.perf_counter() - t
        candidates[name] = (
            x,
            mask,
            dict(
                model=model,
                first_s=first_s,
                feature_s=feature_s,
                fit_score_s=decode_s,
                show_s=show_s,
                changed_from_first=(mask != candidates["first"][1]).any(1).sum()
                if candidates
                else 0,
            ),
        )
    answers = book.marks(release=True)
    draw = np.random.default_rng(614).multinomial(
        len(book), np.full(len(book), 1.0 / len(book)), size=5000
    )
    table = {}
    boot = {}
    for name, (x, mask, extra) in candidates.items():
        stats = level_stats(book, answers, x, mask, original=(name == "first"))
        table[name] = dict(profile=key, method=name, **stats, **extra)
        boot[name] = estimates(book, answers, x, mask, draw)
        check = estimates(book, answers, x, mask, np.ones((1, len(book)), int))
        assert all(
            np.isclose(v[0], stats[k], atol=1.0e-11, equal_nan=True) for k, v in check.items()
        )
        print(
            key,
            name,
            extra["model"],
            *[round(stats[c], 5) for c in ("obj", "map", "p80", "signed")],
            flush=True,
        )
    diff = list(differences(key, table, boot))
    write("nonempty_test_" + key, list(table.values()))
    write("nonempty_diff_" + key, diff)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        run(key)
