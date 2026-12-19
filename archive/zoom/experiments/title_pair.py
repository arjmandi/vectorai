"""Diagnostics of pre-existing per-question and per-title scores. No refitting."""

import sys

import numpy as np

from src.matching_read import PROBES
from src.rays_score import resample
from src.title_pair import check, evaluate
from src.velocity_store import check_seals

from .matching_grade import emit, rows, setup

BOOKS = (24, 27, 32, 41)
SELECT = {"original", "fixed_slope256", "fixed_ordinary256", "direct256", "field256"}


def raw_tables(panel, controls):
    for j, scale in enumerate(PROBES):
        for i, record in enumerate((*panel.methods, "original")):
            yield record, scale, panel.mass[j, i], panel.lengths
    for name in sorted(controls):
        yield name, "", controls[name], np.ones_like(panel.lengths)


def intervals(score, boot, controls):
    data = []
    check(len(boot) == 2 * len(SELECT) + len(controls))
    for (name, scale), x in boot.items():
        low, high = np.quantile(x, [0.025, 0.975])
        item = score[name, scale]
        for ref in ("largest", "centroid", "original"):
            key = (ref, (scale or 1.0) if ref == "original" else "")
            delta = (x - boot[key]) * 100
            lo, hi = np.quantile(delta, [0.025, 0.975])
            data.append(
                dict(
                    record=name,
                    strength=scale,
                    average=item,
                    lower=low,
                    upper=high,
                    reference=key[0],
                    ref_strength=key[1],
                    ref_average=score[key],
                    difference_pp=100 * (item - score[key]),
                    lo_pp=lo,
                    hi_pp=hi,
                    positive_draws=int((delta > 0).sum()),
                    resamples=len(x),
                )
            )
    return data


def run(act):
    check(act in ("export", "verify", "replay"))
    check_seals(
        "RAYS-RESULTS",
        "MATCHING-READY",
        "MATCHING-READ",
        "MATCHING-ANALYSIS",
        "MATCHING-RESULTS",
        "TITLE-PAIR-PLAN",
        "TITLE-PAIR-CODE",
    )
    if act != "export":
        check_seals("TITLE-PAIR-RESULTS")
    panel, pools, controls = setup()
    check(len(pools["same_bytes"]) == 72)
    check(np.bincount(panel.owner).tolist() == [120, 89, 77, 120])
    expected = {(r["record"], r["strength"]): int(r["correct"]) for r in rows("matching_origins")}
    rng = resample(panel.owner)
    draws = [np.ascontiguousarray(rng[:, panel.owner == i], dtype="d") for i in range(4)]
    check(all((d.sum(axis=1) == d.shape[1]).all() for d in draws))
    del rng
    scores, replicas, results, detail = {}, {}, [], []
    for name, strength, raw, denom in raw_tables(panel, controls):
        include = name in SELECT or name in controls
        item, pairs, boot = evaluate(raw, panel.owner, denom, draws if include else None)
        check(item["first"] == expected[name, str(strength)])
        check((name, strength) not in scores)
        scores[name, strength] = item["average"]
        results.append(dict(record=name, strength=strength, **item))
        for (i, j), comparison in pairs.items():
            n, m = comparison.outcome.shape
            count = np.bincount(comparison.outcome.ravel(), minlength=3)
            limit = np.max(np.arange(n + 1) + comparison.frontier)
            detail.append(
                dict(
                    record=name,
                    strength=strength,
                    left=BOOKS[i],
                    right=BOOKS[j],
                    first_n=n,
                    second_n=m,
                    pairs=n * m,
                    correct=count[2],
                    ties=count[1],
                    wrong=count[0],
                    rate=(count[2] + count[1] / 2) / (n * m),
                    threshold_bound=limit,
                )
            )
        if include:
            replicas[name, strength] = boot
            print(name, strength, item["first"], item["offset_bound"], item["average"], flush=True)
    check(len(scores) == len(expected) == 154)
    check(scores["largest", ""] == 0.5)
    for k, table in (
        ("title_totals", results),
        ("title_pairs", detail),
        ("title_intervals", intervals(scores, replicas, controls)),
    ):
        emit(k, table, act)
        print(act, k, len(table), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
