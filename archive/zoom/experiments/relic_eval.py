"""Measure true quote containment, one-to-five zoom, the published fuzzy test and source visits."""

import json
import sys
from itertools import product

import numpy as np

from src.data import OUT, RESULTS
from src.literary import CONTROLS
from src.quote_path import resolve, scores

from .common import bootstrap, write
from .relic_data import books
from .relic_fit import Panel
from .relic_responses import METRICS, metrics


def loaded(name):
    p = Panel(name)
    with np.load(RESULTS / f"letters_{name}_scores.npz") as f:
        assert np.array_equal(f["ids"], p.ids) and np.array_equal(f["rows"], p.rows)
        raw = {k: f[k] for k in ["cover", "middle", "center", "symmetric"]}
    return p, raw


def address(p, center, width):
    w = np.broadcast_to(width, center.shape)
    s = np.minimum(p.n - w, np.maximum(0, center - w // 2))
    t = s + w
    return s, t


def utility(p, plan):
    y = []
    for i, w in enumerate([1, 3, 5]):
        full, rec, f = p.outcome(plan[:, i], w)
        y.append([full.mean(), rec.mean(), f.mean(), np.mean(0.5 * full + 0.5 * rec)])
    return np.array(y)


def select():
    p, raw = loaded("val")
    rows = []
    for m, w, t in product(
        [0.0, 0.25, 0.5, 0.75], [(1, 1, 1), (2, 1, 1), (1, 1, 2), (0.5, 1, 2)], [0.65, 1.0, 1.45]
    ):
        cfg = dict(mix=m, weight=w, temperature=t)
        u = scores(raw, **cfg)
        for tag in ["joint", "greedy", "free", "centered"]:
            ids = resolve(p.ids, p.n, u, tag)
            z = utility(p, ids)
            rows.append(
                dict(
                    method=tag,
                    settings=json.dumps(cfg),
                    focus=z[0, -1],
                    paragraph=z[1, -1],
                    expanded=z[2, -1],
                    total=z[:, -1].mean(),
                    coverage5=z[2, 0],
                )
            )
    params = {}
    for tag in ["joint", "greedy", "free", "centered"]:
        best = max((r for r in rows if r["method"] == tag), key=lambda r: r["total"])
        params[tag] = json.loads(best["settings"])
        print("selection", best, flush=True)
    opt = []
    for co, mi, sy in product(
        [0.0, 0.25, 0.5, 1.0, 2.0, 4.0], [0.0, 0.25, 0.5, 1.0], [0.0, 0.25, 0.5, 1.0]
    ):
        u = raw["cover"] + co * raw["center"] + mi * raw["middle"] + sy * raw["symmetric"]
        choice = p.ids[p.i, u.argmax(1)]
        hit, rec, f = p.outcome(choice, 5)
        opt.append(
            dict(
                center=co, middle=mi, symmetric=sy, full=hit.mean(), recall=rec.mean(), f1=f.mean()
            )
        )
    top = max(opt, key=lambda v: (v["full"], v["recall"]))
    params["best5"] = {k: top[k] for k in ["center", "middle", "symmetric"]}
    write("letters_policy", rows)
    write("letters_weights", opt)
    print("full five", top, flush=True)
    (OUT / "letters.json").write_text(json.dumps(params, indent=2) + "\n")


def ranked(raw, config):
    return raw["cover"] + sum(v * raw[k] for k, v in config["best5"].items())


def paths(p, raw, config):
    out = {}

    def constant(q):
        return np.repeat(q[:, None], 3, 1)

    for i, name in enumerate(CONTROLS):
        out[name] = constant(p.control[:, i])
    for key, v in raw.items():
        out[key] = constant(p.ids[p.i, v.argmax(1)])
    out["weighted"] = constant(p.ids[p.i, ranked(raw, config).argmax(1)])
    for name in ("joint", "greedy", "free", "centered"):
        out[name] = resolve(p.ids, p.n, scores(raw, **config[name]), name)
    u = scores(raw, **config["joint"])
    for kind in ["greedy", "free", "centered"]:
        out["same_" + kind] = resolve(p.ids, p.n, u, kind)
    return out


def evaluate(p, novels, centers, w, use_text=True):
    full, rec, f1 = p.outcome(centers, w)
    a, b = address(p, centers, w)
    original = (a <= np.array([v["start"] for v in p.labels])) & (
        b >= np.array([v["start"] + v["length"] for v in p.labels])
    )
    table = dict(
        covered=full.astype(float),
        original=original.astype(float),
        recall=rec,
        sentence_f1=f1,
        utility=0.5 * full + 0.5 * rec,
        any_hit=(rec > 0).astype(float),
        exact=((a == p.start) & (b == p.end)).astype(float),
    )
    if use_text:
        v = np.stack(
            [
                metrics(" ".join(novels[t][lo:hi]), y["quote"])
                for t, lo, hi, y in zip(p.group, a, b, p.labels, strict=True)
            ]
        )
        table.update(dict(zip(METRICS, v.T, strict=True)))
    return table, a, b


def assess(name):
    p, raw = loaded(name)
    conf = json.loads((OUT / "letters.json").read_text())
    novels = books() if name == "test" else None
    source = {"all": p.i >= 0}
    if name == "test":
        source.update(
            {
                "human": np.array([v["human"] for v in p.labels]),
                "close": np.array([v["close"] for v in p.labels]),
            }
        )
        source.update({t: p.group == t for t in sorted(set(p.group))})
    report = []
    interval = []
    all_values = {}
    save = {}
    plans = paths(p, raw, conf)
    for method, seq in plans.items():
        loss = np.zeros(len(seq), int)
        olda, oldb = None, None
        utility_total = np.zeros(len(seq))
        save[method] = seq
        for offset, w in enumerate([1, 3, 5]):
            y, a, b = evaluate(p, novels, seq[:, offset], w, novels is not None)
            if offset > 0:
                loss += (a > olda) | (b < oldb)
            olda, oldb = a, b
            if method not in ["free", "same_free"]:
                assert not loss.any()
            utility_total += y["utility"] / 3.0
            for group, idx in source.items():
                report.append(
                    dict(
                        method=method,
                        width=w,
                        group=group,
                        n=int(idx.sum()),
                        **{k: z[idx].mean() for k, z in y.items()},
                        drops=loss[idx].mean(),
                        path=utility_total[idx].mean() if w == 5 else np.nan,
                    )
                )
            all_values[method, w] = y
            if w == 5:
                all_values[method, "path"] = dict(path=utility_total)
    if name == "test":
        for method, base, w in [
            (a, b, 5)
            for a, b in [
                ("weighted", "bm25"),
                ("weighted", "symmetric"),
                ("cover", "symmetric"),
                ("flow", "unordered"),
                ("flow", "reversed"),
                ("flow", "impulses"),
                ("joint", "weighted"),
                ("joint", "free"),
                ("joint", "same_greedy"),
            ]
        ] + [
            ("joint", k, "path")
            for k in ["free", "same_free", "same_greedy", "weighted", "greedy", "centered"]
        ]:
            for key, x in all_values[method, w].items():
                delta, lo, hi = bootstrap(x - all_values[base, w][key], p.group, n=3500)
                interval.append(
                    dict(
                        method=method, control=base, width=w, metric=key, delta=delta, lo=lo, hi=hi
                    )
                )
        refs = np.load(RESULTS / "relic_responses.npz")
        for method, w in product(["weighted", "joint"], [1, 3, 5]):
            for ref in list(refs.keys()):
                if ref in ("metrics", "human"):
                    continue
                for metric in ["partial", "full", "f1", "words", "whole_similarity"]:
                    delta, lo, hi = bootstrap(
                        all_values[method, w][metric] - refs[ref][:, METRICS.index(metric)],
                        p.group,
                        n=3500,
                    )
                    interval.append(
                        dict(
                            method=method,
                            control=ref,
                            width=w,
                            metric=metric,
                            delta=delta,
                            lo=lo,
                            hi=hi,
                        )
                    )
        write("letters_" + name + "_diff", interval)
    write("letters_" + name, report)
    np.savez_compressed(RESULTS / f"letters_{name}_paths.npz", **save)
    for r in report:
        if r["group"] == "all" and r["width"] == 5:
            print(
                name,
                r["method"],
                *[
                    round(r[k], 4)
                    for k in ["covered", "recall", "path", "drops", "partial", "full", "f1"]
                    if k in r
                ],
                flush=True,
            )

    # Additional upper bounds for reranking. A diverse ranking only uses predictions.
    v = ranked(raw, conf)
    y = p.outcome(p.ids, 5)
    opts = []
    for dist in [0, 2, 4, 8]:
        observed = v.copy()
        ok = np.zeros(len(p.i), bool)
        best = np.zeros(len(p.i))
        valid = []
        for level in range(1, 81):
            pick = observed.argmax(1)
            use = np.isfinite(observed[p.i, pick])
            valid.append(use)
            ok |= use & y[0][p.i, pick]
            best = np.maximum(best, use * y[1][p.i, pick])
            observed[np.abs(p.ids - p.ids[p.i, pick, None]) <= dist] = -np.inf
            if level in [1, 2, 3, 4, 5, 8, 12, 16, 24, 32, 48, 64, 80]:
                opts.append(
                    dict(
                        level=level,
                        exclude=dist,
                        candidates=np.asarray(valid).sum(0).mean(),
                        full=ok.mean(),
                        recall=best.mean(),
                    )
                )
    write("letters_" + name + "_ceiling", opts)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "select":
            select()
        else:
            assess(job)
