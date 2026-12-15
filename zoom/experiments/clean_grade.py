"""Reproduce the two official aggregation variants and compare actual saved predictions."""

import json
import sys
import time

import numpy as np

from experiments.clause_inference import write
from experiments.clean_choose import SELECT, comparisons
from experiments.clean_fetch import SPEC, array, overlap
from src.clause_data import read
from src.clean_rule import display
from src.clean_stat import facts, ranking, resample, summarize
from src.opinion_law import show

PUBLISHED = {
    ("clean", "laya"): (0.848, 0.775, 0.832, 0.759, 0.746, 0.715, 0.176),
    ("official", "laya"): (0.855, 0.784, 0.840, 0.783, 0.757, 0.730, 0.173),
    ("clean", "single"): (0.850, 0.783, 0.837, 0.757, 0.752, 0.722, 0.167),
    ("official", "single"): (0.860, 0.797, 0.846, 0.788, 0.762, 0.735, 0.167),
    ("clean", "plain"): (0.696, 0.519, 0.689, 0.511, 0.616, 0.589, 0.346),
    ("official", "plain"): (0.705, 0.558, 0.702, 0.532, 0.622, 0.595, 0.357),
    ("clean", "nli"): (0.261, 0.050, 0.119, 0.036, 0.181, 0.165, 0.462),
    ("official", "nli"): (0.253, 0.049, 0.118, 0.035, 0.178, 0.163, 0.466),
    ("clean", "haiku"): (None, None, None, None, 0.600, 0.565, 0.199),
    ("official", "haiku"): (None, None, None, None, 0.597, 0.565, 0.210),
}
FIELDS = ("topic_ap", "topic_p80", "pooled_ap", "pooled_p80", "f1", "signed", "false")
PRIMARY = ("topic_ap", "f1", "add")


def outputs(b, ans, mode):
    cut = json.loads(SELECT.read_bytes())
    if mode == "first":
        for name in SPEC["files"]:
            if not name.startswith("used"):
                u, p, tau = array(name, b, ans)
                yield name, u, p, tau, None, None
    for part in ["first"] if mode == "first" else ["external"]:
        for name, prob, sign, x, alt in comparisons(b, "test", part):
            yield name, prob, sign, cut[name], x, alt
    if mode == "external":
        for name, prob, sign, x, alt in comparisons(b, "test", "first"):
            if name in ("one_direct", "one_new"):
                yield name, prob, sign, cut[name], x, alt
        u, p, tau = array("laya", b, ans)
        yield "laya", u, p, tau, None, None


def compare(rows, tables):
    for (split, source), values in tables.items():
        name = "one_new"
        if source == name:
            continue
        model = rows[split, name]
        ref = rows[split, source]
        for k, r in values.items():
            if k not in tables[split, name]:
                continue
            primary = split == "clean" and source == "laya" and k in PRIMARY
            z = tables[split, name][k] - r
            alpha = 0.025 / 3 if primary else 0.025
            lo, hi = np.nanquantile(z, [alpha, 1 - alpha])
            yield dict(
                split=split,
                method=name,
                reference=source,
                metric=k,
                primary=int(primary),
                a=model[k],
                b=ref[k],
                delta=model[k] - ref[k],
                level=1 - 2 * alpha,
                reps=np.isfinite(z).sum(),
                low=lo,
                high=hi,
            )


def run(mode):
    if mode not in ("first", "external"):
        raise ValueError(mode)
    b = read("test")
    ans = b.marks(release=True)
    split = np.array([row["clean"] for row in overlap(b)], bool)
    subsets = {"clean": split, "official": np.ones(len(b), bool), "similar": ~split}
    table = {}
    draws = {}
    checks = []
    costs = []
    t0 = time.perf_counter()
    for name, u, polarity, tau, x, alt in outputs(b, ans, mode):
        tick = time.perf_counter()
        add, rank = display(b, u)
        masks = dict(add=add, rank=rank)
        common = time.perf_counter() - tick
        if x is not None:
            masks["native"] = show(b, x)
        v = facts(b, ans, u, polarity, tau, masks)
        for part, ids in subsets.items():
            point = summarize(b, ans, u, ids, v, alt)
            if (part, name) in PUBLISHED:
                for k, expected in zip(FIELDS, PUBLISHED[part, name], strict=True):
                    if expected is not None:
                        checks.append(
                            dict(
                                model=name,
                                split=part,
                                metric=k,
                                reference=expected,
                                observed=point[k],
                                matched=int(abs(point[k] - expected) < 0.000501),
                            )
                        )
            if part != "similar" and name not in (
                "batch1",
                "batch2",
                "batch4",
                "batch8",
                "batch17",
            ):
                draws[part, name] = resample(b, ans, u, ids, v)
            table[part, name] = dict(
                method=name,
                split=part,
                docs=ids.sum(),
                tau=tau,
                native=np.nan,
                native_48=np.nan,
                native_112=np.nan,
                native_224=np.nan,
                native_words=np.nan,
            )
            table[part, name].update(point)
            if part == "clean":
                print(
                    name,
                    *[
                        round(point[k], 5)
                        for k in ("topic_ap", "pooled_ap", "f1", "false", "add", "rank")
                    ],
                    round(time.perf_counter() - t0, 2),
                    flush=True,
                )
        costs.append(dict(name=name, common=common, with_metrics=time.perf_counter() - tick))
    diff = list(compare(table, draws))
    for label, items in [
        ("scores", list(table.values())),
        ("diff", diff),
        ("parity", checks),
        ("timing", costs),
    ]:
        write("clean_" + label + "_" + mode, items)
    print("verified", sum(x["matched"] for x in checks), len(checks), flush=True)
    for r in diff:
        if r["primary"]:
            print(r["metric"], *[round(r[k], 6) for k in ("delta", "low", "high")], flush=True)
    if mode == "first":
        rows = []
        for seed in range(3):
            g = np.random.default_rng(seed)
            s = np.zeros(ans.marked.shape)
            for i, r in enumerate(b.rows):
                for j in range(len(b.keys)):
                    if ans.tag[i, j]:
                        s[r, j] = g.random(r.stop - r.start)
            p = ranking(b, ans, s, subsets["official"])
            from src.clause_metric import pr

            ap = [
                pr(ans.marked[b.rows[i], j], s[b.rows[i], j])[0]
                for i, j in zip(*ans.tag.nonzero(), strict=True)
            ]
            rows.append(dict(seed=seed, pair_ap=np.mean(ap), **p))
        write("clean_random", rows)
    if not all(x["matched"] for x in checks):
        raise ArithmeticError("Check upstream aggregates")


if __name__ == "__main__":
    run(sys.argv[1])
