"""Score immutable second turns. Equal mass per origin and per kind of change."""

import csv
import hashlib
from collections import Counter

import numpy as np
import orjson

from src.data import RESULTS
from src.echo import SCHEDULES, THRESHOLDS, best_cutoff, decide
from src.fact_metrics import answer, grade
from src.two_scoring import components

from .common import write
from .echo_input import ORDER, aligned, problems
from .echo_run import load
from .intent_probe import sample
from .two_stats import draw

MAIN = "flow.compose"
REF = ("flow.fresh", "flow.typed", "flow.copy", "flow.quora", "flow.without_facts", "local.compose")
COLUMNS = (
    "em",
    "f1",
    "copy",
    "project",
    "fresh",
    "empty",
    "matches_original_key",
    "contained",
    "copies_wrong",
)
SEED = 221206


def verified(label):
    with (RESULTS / f"echo_{label}_run.csv").open() as f:
        meta = next(csv.DictReader(f))
    digest = hashlib.sha256()
    values = list(load(label))
    for row in values:
        digest.update(orjson.dumps(row) + b"\n")
    if len(values) != int(meta["n"]) or digest.hexdigest() != meta["sha256"]:
        raise ArithmeticError("Unverified predictions")
    return values


def masks(origins, kinds, eligible, different, unique):
    side = kinds == "edit"
    allowed = unique & different & eligible[origins]
    n = len(eligible)
    left, right = [np.bincount(origins[allowed & a], minlength=n) for a in (side, ~side)]
    keep = (left > 0) & (right > 0)
    main = keep[origins] & allowed
    edited = (main & side) / np.maximum(1, left[origins])
    rewritten = (main & ~side) / np.maximum(1, right[origins])
    balanced = (edited + rewritten) / 2
    if not keep.any() or not np.allclose(np.bincount(origins, balanced, minlength=n), keep):
        raise ArithmeticError("Unbalanced origins")
    human = np.char.startswith(kinds, "human")
    return {
        "balanced": balanced,
        "edit": edited,
        "rewrite": rewritten,
        "ordinary": main,
        "human": main & human,
        "model": main & ~side & ~human,
        "released": np.ones(len(origins), bool),
        "all_rewrites": ~side,
        "all_human": human,
        "all_edited": side,
        "unchanged": ~different,
        **{"all_" + k: kinds == k for k in ORDER},
    }, keep


def references(q):
    labels = []
    eligible = []
    keys = {}
    seen = set()
    mismatch = Counter()
    for j, i, data, first, edited in aligned():
        if j != len(labels) or len(data["answers"]) != 1:
            raise ValueError("Check origin")
        orig = answer(first["answer"])
        alt = answer(data["answers"][0])
        later = answer(edited["answer"])
        keys[j] = (orig, alt, later)
        labels.append(first["supporting_facts"])
        bad = sample(edited["question"])
        same = first["question"] == data["original_question"]
        eligible.append(j >= 12 and i >= 4 and not bad and same)
        mismatch.update(
            jang_initial=int(j < 12),
            ho_initial=int(i < 4),
            diagnostic=int(bad),
            origin_diff=int(not same),
            raw_key_diff=int(first["answer"] != data["answers"][0]),
            key_diff=int(orig != alt),
            edit_key_diff=int(orig != later),
            opposing_keys=int(later != alt),
        )
    n = len(q)
    origins, kinds = [np.asarray([row[z] for row in q]) for z in (1, 3)]
    gold, original, unique, different = [], [], [], []
    for _, j, _, kind, old, after in q:
        key = (j, kind == "edit", after.question)
        unique.append(key not in seen)
        seen.add(key)
        different.append(old.question != after.question)
        base, paraphrase, changed = keys[j]
        original.append(base)
        gold.append(changed if kind == "edit" else paraphrase)
    panels, keep = masks(
        origins, kinds, np.asarray(eligible), np.asarray(different), np.asarray(unique)
    )
    retained = np.flatnonzero(keep)
    linked = components([labels[j] for j in retained])
    mismatch.update(
        origins=len(labels),
        rows=n,
        main_origins=len(retained),
        unchanged=n - sum(different),
        repeat=n - sum(unique),
        linked=len(set(linked)),
        largest=max(Counter(linked).values()),
    )
    write("echo_input", [dict(mismatch)])
    return panels, origins, kinds, retained, linked, gold, original


def score(text, target, original, action):
    pred = answer(text)
    em, f, *_ = grade(pred, target)
    return (
        em,
        f,
        int(action == "copy"),
        int(action == "project"),
        int(action == "fresh"),
        int(not text),
        int(pred == original),
        int(bool(target) and target in pred),
        int(action == "copy" and not em),
    )


def weighted(data, origins, weights, n):
    out = np.zeros((n, data.shape[1]))
    np.add.at(out, origins, weights[:, None] * data)
    return out


def paired(arr, origins, weight, ids, linked, draws=10000):
    methods = list(arr)
    elements = np.column_stack([arr[m][:, :2] for m in methods])
    means = weighted(elements, origins, weight, int(origins.max() + 1))[ids]
    out = []
    for unit, idx in [("sources", np.asarray(linked)), ("origins", np.arange(len(ids)))]:
        keys, index = np.unique(idx, return_inverse=True)
        agg = np.zeros((len(keys), 1 + means.shape[1]))
        np.add.at(agg, index, np.column_stack([np.ones(len(means)), means]))
        draws_ = np.vstack(list(draw(agg, SEED, n=draws)))
        k = methods.index(MAIN) * 2
        for ref in [k for k in methods if k != MAIN]:
            h = methods.index(ref) * 2
            for t, metric in enumerate(("em", "f1")):
                obs = means[:, k + t] - means[:, h + t]
                z = draws_[:, k + t] - draws_[:, h + t]
                a = 0.025 / len(REF)
                low, high, lo, hi = np.quantile(z, [0.025, 0.975, a, 1 - a])
                out.append(
                    dict(
                        method=MAIN,
                        reference=ref,
                        unit=unit,
                        metric=metric,
                        primary=int(ref in REF and unit == "sources" and metric == "em"),
                        n=len(ids),
                        groups=len(keys),
                        largest=int(agg[:, 0].max()),
                        draws=draws,
                        seed=SEED,
                        value=means[:, k + t].mean(),
                        base=means[:, h + t].mean(),
                        difference=obs.mean(),
                        higher=int((obs > 1e-10).sum()),
                        lower=int((obs < -1e-10).sum()),
                        lo=low,
                        hi=high,
                        adjusted_low=lo,
                        adjusted_high=hi,
                    )
                )
    if sum(r["primary"] for r in out) != len(REF):
        raise ValueError("Primary effects missing")
    return out


def main():
    q = problems()
    panels, origins, kinds, ids, linked, gold, previous = references(q)
    sim = verified("scores")
    scores = {name: np.asarray([v[1][name] for v in sim]) for name in THRESHOLDS}
    mean = {}
    summary = []
    thresholds = []
    details = []
    tags = []
    for arm in ("flow", "local"):
        saved = verified(arm)
        events = {s: [] for s in SCHEDULES}
        for item, (key, status, _source, hit, raw), (k, numbers), a, p in zip(
            q, saved, sim, gold, previous, strict=True
        ):
            if k != key or key != item[0].hex():
                raise ArithmeticError("Wrong scores")
            for name in SCHEDULES:
                action = decide(name, status, hit, numbers)
                events[name].append(score(raw[action][0], a, p, action))
        meta = np.asarray([s[1] for s in saved])
        tags.append(meta)
        for policy, values in events.items():
            data = np.asarray(values, float)
            key = arm + "." + policy
            mean[key] = data
            for panel, w in panels.items():
                target = np.flatnonzero(w)
                if not len(target):
                    continue
                avg = np.average(data, axis=0, weights=w)
                summary.append(
                    dict(
                        method=key,
                        group=panel,
                        n=len(target),
                        origins=len(set(origins[target])),
                        **dict(zip(COLUMNS, avg, strict=True)),
                    )
                )
                if policy == "compose" and panel in ("rewrite", "edit", "human"):
                    for state in np.unique(meta[target]):
                        subset = w * (meta == state)
                        avg = np.average(data, axis=0, weights=subset)
                        details.append(
                            dict(
                                arm=arm,
                                panel=panel,
                                status=state,
                                n=int(np.count_nonzero(subset)),
                                fraction=subset.sum() / w.sum(),
                                **dict(zip(COLUMNS, avg, strict=True)),
                            )
                        )
        before = mean[arm + ".copy"][:, 0]
        fallback = mean[arm + ".typed"][:, 0]
        for name, val in scores.items():
            for panel in ("balanced", "released", "rewrite", "edit", "human"):
                w = panels[panel]
                cut, best = best_cutoff(val, before, fallback, w)
                signal = val >= cut
                exact = np.where(signal, before, fallback)
                if not np.isclose(np.average(exact, weights=w), best):
                    raise ArithmeticError("Threshold replay")
                thresholds.append(
                    dict(
                        arm=arm,
                        score=name,
                        group=panel,
                        cutoff=cut,
                        em=best,
                        requested_copy=np.average(signal, weights=w),
                    )
                )
    write("echo_grade", summary)
    write("echo_status", details)
    write("echo_oracle", thresholds)
    result = paired(mean, origins, panels["balanced"], ids, linked)
    write("echo_effects", result)
    np.savez_compressed(
        RESULTS / "echo_paired.npz",
        origin=origins,
        kind=kinds,
        weight=panels["balanced"],
        ids=ids,
        groups=np.asarray(linked),
        change=np.asarray(tags),
        **scores,
        **{k: v[:, :5] for k, v in mean.items()},
    )
    for r in result:
        if r["primary"]:
            print(
                r["reference"],
                *(
                    round(r[k] * 100, 3)
                    for k in ("value", "base", "difference", "adjusted_low", "adjusted_high")
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
