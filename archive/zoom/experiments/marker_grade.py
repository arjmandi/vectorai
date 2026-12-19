"""Held marker grading on already explored document panels. No model selection."""

import json
import time

import numpy as np

from src.clause_data import read
from src.clean_serve import additive
from src.clean_stat import averages, facts, macro_resample, summarize
from src.marker_plan import DIVISORS, UNITS, ideal, panels
from src.opinion_buy import order

from .clean_choose import SELECT, comparisons
from .clean_fetch import array, overlap
from .common import write
from .marker_fit import stored
from .marker_inputs import AREA, cache
from .marker_replay import PURCHASE, RANDOM, exposed, policy


def sample(book, sets):
    ids = np.zeros((len(sets), len(book)), np.int32)
    for i, g in enumerate(sets):
        ids[i, g.docs] = 1
    if np.any(ids.sum(0) != 1):
        raise ArithmeticError("Groups overlap")
    counts = np.random.default_rng(4489).multinomial(
        len(sets), [1.0 / len(sets)] * len(sets), size=5000
    )
    return (counts @ ids).astype(np.int32)


def controls(b, ans):
    for k in ("laya", "single", "batch17"):
        yield k, *array(k, b, ans)
    cutoff = json.loads(SELECT.read_bytes())
    for name, p, polarity, _, _ in comparisons(b, "test", "external"):
        if name in ("bert", "paid_direct", "paid_new"):
            yield name, p, polarity, cutoff[name]


def chance(book, ans, sets, scheduled, split, draw, before, after, tau, main):
    raw = ans.marked.ravel()
    loc = np.repeat(np.arange(len(book)), np.diff(book.ptr) * len(book.keys))
    rows = []
    hits = []
    predicted = []
    releases = []
    for j in range(RANDOM):
        visible = exposed(sets, scheduled[f"random{j}"])
        z = np.where(visible, after, before) >= tau
        hits.append(np.bincount(loc, z & raw, minlength=len(book)))
        predicted.append(np.bincount(loc, z, minlength=len(book)))
        releases.append(visible.sum())
    references = np.bincount(loc, raw, minlength=len(book))
    numerator = 2 * np.stack(hits)
    den = np.stack(predicted) + references
    for part, v in split.items():
        w = draw * v
        score = (numerator @ v) / np.maximum(den @ v, 1)
        resampled = (w @ numerator.T) / np.maximum(w @ den.T, 1)
        main[part, "random"] = dict(f1=score.mean()), dict(f1=resampled.mean(1))
        rows.append(
            dict(
                split=part,
                n=len(score),
                mean=score.mean(),
                sd=score.std(ddof=1),
                low=score.min(),
                high=score.max(),
                released=np.mean(releases),
                cutoff=tau,
            )
        )
    write("marker_random", rows)


def compare(main, spec):
    for (part, name), (point, dist) in main.items():
        if part == "similar":
            continue
        for anchor in ("primary_8", "paid_new", "all"):
            if name == anchor or (part, anchor) not in main:
                continue
            if anchor != "primary_8" and name not in (
                "laya",
                "none",
                "single",
                "paid_direct",
                "primary_8",
            ):
                continue
            left, s = main[part, anchor]
            for k, v in dist.items():
                if k not in s:
                    continue
                delta = s[k] - v
                flag = (
                    part == "clean"
                    and anchor == "primary_8"
                    and name in (spec["best"], "random", "none", "laya")
                    and k == "f1"
                )
                q = 0.025 / (4 if flag else 1)
                lo, hi, low, high = np.nanquantile(delta, [q, 1 - q, 0.025, 0.975])
                yield dict(
                    split=part,
                    method=anchor,
                    control=name,
                    metric=k,
                    delta=left[k] - point[k],
                    a=left[k],
                    b=point[k],
                    primary=int(flag),
                    lo=lo,
                    hi=hi,
                    level=1 - 2 * q,
                    nominal_low=low,
                    nominal_high=high,
                    n=np.isfinite(delta).sum(),
                )


def grade():
    begin = time.perf_counter()
    ordered = stored(PURCHASE)
    spec = policy()
    cut = spec["thresholds"]
    data = stored(cache("test"))
    result = stored(AREA / "resolved-test.npz")
    before = result["before"]
    after = result[spec["update"]]
    sign = result["sign"]
    b = read("test")
    sets = panels(b, data, order(b.text))
    draw = sample(b, sets)
    ans = b.marks(release=True)
    mask = np.array([r["clean"] for r in overlap(b)], bool)
    split = {"clean": mask, "official": np.ones(len(b), bool), "similar": ~mask}
    tables = {}
    stats = []
    checks = []

    def record(name, p, polarity, threshold):
        v = facts(b, ans, p, polarity, threshold, dict(add=additive(b, p)))
        for part, include in split.items():
            point = summarize(b, ans, p, include, v)
            sample = draw * include
            distribution = averages(v, sample)
            if part == "clean" and name in (
                "none",
                "primary_8",
                "laya",
                "paid_new",
                "all",
                "single",
                spec["best"],
            ):
                distribution["topic_ap"] = macro_resample(b, ans, p, sample)
            tables[part, name] = point, distribution
            t = float(threshold) if np.isscalar(threshold) else np.nan
            stats.append(dict(method=name, split=part, docs=include.sum(), threshold=t, **point))
            if part == "clean":
                print(
                    name,
                    *[round(point[z], 6) for z in ("f1", "topic_ap", "add")],
                    round(time.perf_counter() - begin, 3),
                    flush=True,
                )

    def transfer(k, end=after):
        revealed = exposed(sets, ordered[k])
        return np.where(revealed, end, before).reshape(sign.shape)

    for k in ("none", "all"):
        record(k, transfer(k), sign, cut[k])
    with np.load(AREA / "fee-test.npz") as f:
        for d in DIVISORS:
            key = f"primary_{d}"
            score = transfer(key)
            record(key, score, sign, cut["primary"])
            if d == 8:
                record(
                    "root", transfer(key, result["binned"]), sign, f[f"t{d}"].reshape(sign.shape)
                )
            proposed = score >= cut["primary"]
            for part, inc in split.items():
                base = before.reshape(sign.shape) >= cut["primary"]
                actual = ans.marked
                idx = np.repeat(inc, np.diff(b.ptr))[:, None]
                changed = (base != proposed) & idx
                checks.append(
                    dict(
                        split=part,
                        divisor=d,
                        affected=changed.sum(),
                        beneficial=(changed & (proposed == actual)).sum(),
                        damaged=(changed & (proposed != actual)).sum(),
                        pos_earned=(changed & proposed & actual).sum(),
                        neg_saved=(changed & ~proposed & ~actual).sum(),
                    )
                )
    for method in UNITS[1:]:
        key = method + "_8"
        p = transfer(key)
        record(method, p, sign, cut[method])
        if cut[method] != cut["primary"]:
            record(method + "_common", p, sign, cut["primary"])
    record("random_draw0", transfer("random0"), sign, cut["random"])
    for k, u, polarity, tau in controls(b, ans):
        record(k, u, polarity, tau)
    chance(b, ans, sets, ordered, split, draw, before, after, cut["random"], tables)
    write("marker_scores", stats)
    write("marker_changes", checks)
    rows = list(compare(tables, spec))
    write("marker_diff", rows)
    primary = [r for r in rows if r["primary"]]
    if len(primary) != 4:
        raise ArithmeticError("Check family size")
    for r in primary:
        print(r["control"], r["delta"], r["lo"], r["hi"], flush=True)
    upper = []
    for name, keep in split.items():
        active = np.repeat(keep, np.diff(b.ptr) * len(b.keys))
        for d in DIVISORS:
            maximum = ideal(
                sets,
                d,
                ans.marked.ravel(),
                active,
                before >= cut["primary"],
                after >= cut["primary"],
            )
            actual = tables[name, f"primary_{d}"][0]["f1"]
            if actual > maximum["lower"] + 1e-8:
                raise ArithmeticError("Impossible grade")
            upper.append(dict(split=name, divisor=d, actual=actual, **maximum))
    write("marker_oracle", upper)


if __name__ == "__main__":
    grade()
