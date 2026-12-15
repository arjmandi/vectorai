"""Freeze a reader on separate manuscripts. Disentangle transport, graph, scorer and path."""

import argparse
import json
import time
from itertools import product

import numpy as np
import orjson
import pandas as pd

from src.data import OUT, RESULTS
from src.refraction import Writer, fold, interpolate, stack

from .article_fit import AUDIT, CHOICE, chunks, from_cache
from .common import bootstrap, write
from .path_eval import measurement
from .potential_fit import rewards

SETTINGS = OUT / "article.json"
EXACT = ["short", "medium", "long"]


def choices():
    fractions = [(v, v, v) for v in (0.0, 0.20, 0.45, 0.7, 1.0)]
    fractions.extend(
        [
            (1.0, 0.25, 0.25),
            (0.7, 0.2, 0.7),
            (0.7, 0.45, 0.2),
            (0.45, 0.2, 0.0),
            (0.25, 0.7, 0.25),
            (0.45, 1.0, 0.45),
            (0.7, 0.25, 1.0),
            (0.25, 0.25, 0.7),
            (0.0, 0.45, 0.7),
        ]
    )
    for take, weight, scale in product(
        fractions, [(1, 1, 1), (1.4, 1, 1), (1, 1.4, 1), (1, 1, 1.5)], [0.0, 0.45]
    ):
        yield dict(take=take, weight=weight, scale=scale)


def records(parts, wait=False):
    for name, _i, rows, p in chunks(parts, False, wait):
        for r, emb in from_cache(rows, p):
            yield name, r, emb


def reward(r, f, g):
    return [rewards(f["seq"], s, y) for s, y in zip(g.vertices, r["targets"], strict=True)]


def select(wait=False):
    writer = Writer()
    grid = list(choices())
    arrays = {k: [] for k in ("local", "field")}
    start = time.perf_counter()
    for i, (_, r, x) in enumerate(records(CHOICE, wait)):
        g, f, geo, base, _ = writer.prepare(r["sentences"], r["title"], x)
        target = reward(r, f, g)
        prior = stack(base)
        for k in arrays:
            theta = writer.quality(g, f, geo, base, k)
            trials = []
            for params in grid:
                scores = interpolate(theta, prior, **params)
                views = [g.choose(scores, mode) for mode in ("nested", "independent")]
                trials.append([[a[b] for a, b in zip(target, ix, strict=True)] for ix in views])
            arrays[k].append(trials)
        if (i + 1) % 32 == 0:
            print("choices", i + 1, round(time.perf_counter() - start, 1), flush=True)
    table = []
    config = {}
    for kind, data in arrays.items():
        means = np.mean(np.asarray(data, dtype="d"), axis=0)
        config[kind] = {}
        for j, mode in enumerate(["nested", "independent"]):
            q = means[:, j]
            best = int(q.mean(1).argmax())
            config[kind][mode] = grid[best]
            print(kind, mode, grid[best], q[best], q[best].mean(), flush=True)
            for i, z in enumerate(q):
                table.append(
                    dict(
                        learner=kind,
                        decoder=mode,
                        index=i,
                        settings=json.dumps(grid[i]),
                        macro=z.mean(),
                        **dict(zip(EXACT, z, strict=True)),
                    )
                )
    write("article_select", table)
    SETTINGS.write_text(json.dumps(config, indent=2) + "\n")


def plans(writer, r, emb, cfg):
    t0 = time.perf_counter()
    g, f, geo, base, original = writer.prepare(r["sentences"], r["title"], emb)
    t1 = time.perf_counter()
    prior = stack(base)
    older = [s[: len(t)] for s, t in zip(prior, original.vertices, strict=True)]
    assert all(a == b[: len(a)] for a, b in zip(original.vertices, g.vertices, strict=True))
    oldfree = [
        (0.8 * n + 0.2 * b)[: len(s)] for s, (b, n, _) in zip(original.vertices, base, strict=True)
    ]
    out = {
        "old": original.read(original.choose(older)),
        "old_free": original.read(original.choose(oldfree, "independent")),
        "old_same_free": original.read(original.choose(older, "independent")),
        "expanded": g.read(g.choose(prior)),
        "expanded_free": g.read(g.choose(prior, "independent")),
    }
    clock = {"prepare_s": t1 - t0}
    learned = {}
    policies = {}
    for key in ["field", "local", "step", "direct", "shuffled"]:
        ts = time.perf_counter()
        theta = writer.quality(g, f, geo, base, key)
        setting = cfg["local" if key == "local" else "field"]
        score = interpolate(theta, prior, **setting["nested"])
        name = "strict" if key == "field" else key
        out[name] = g.read(g.choose(score))
        clock[key + "_s"] = time.perf_counter() - ts
        out[key + "_only"] = g.read(g.choose(theta))
        learned[key] = theta
        policies[key] = score
    field = learned["field"]
    out["same_free"] = g.read(g.choose(policies["field"], "independent"))
    out["greedy"] = g.read(g.choose(policies["field"], "greedy"))
    controls = interpolate(learned["local"], prior, **cfg["field"]["nested"])
    out["no_flow"] = g.read(g.choose(controls))
    free = interpolate(field, prior, **cfg["field"]["independent"])
    out["free"] = g.read(g.choose(free, "independent"))
    local = interpolate(learned["local"], prior, **cfg["local"]["independent"])
    out["local_free"] = g.read(g.choose(local, "independent"))
    equal = interpolate(field, prior, cfg["field"]["independent"]["take"])
    before = time.perf_counter()
    out["fold"] = g.read(fold(g, f["lens"], equal))
    clock["fold_s"] = time.perf_counter() - before
    out["capped"] = g.read(fold(g, f["lens"], equal, allowance=0.0))
    cap = int(f["lens"][out["strict"][2]].sum())
    out["matched"] = g.read(fold(g, f["lens"], equal, cap=cap, allowance=0.0))
    # Audits below this line cannot enter any prediction.
    oracle = reward(r, f, g)
    out["oracle"] = g.read(g.choose(oracle))
    out["oracle_free"] = g.read(g.choose(oracle, "independent"))
    ext, u = geo["flow"], geo["u"]
    z = ext.solve(u)
    exact = ext.solve(u, "direct")
    err = float(np.abs(z - exact).max())
    bound = ext.error(u, z)
    assert err <= bound + 1e-10
    check = dict(
        n=len(u),
        edges=ext.w.nnz,
        estimator=bound,
        max_error=err,
        max_step_error=float(np.abs(ext.solve(u, "step") - exact).max()),
        equal=int(out["strict"] == out["direct"]),
        score_error=max(
            float(np.abs(a - b).max()) for a, b in zip(field, learned["direct"], strict=True)
        ),
        strict_paths=g.paths,
        free_paths=int(np.prod(list(map(len, g.vertices)))),
        **clock,
    )
    return out, check, f


def run(parts, wait=False):
    writer = Writer()
    cfg = json.loads(SETTINGS.read_text())
    for name in parts:
        data = []
        choices = []
        audit = []
        t0 = time.perf_counter()
        for i, (_, r, x) in enumerate(records([name], wait)):
            paths, check, f = plans(writer, r, x, cfg)
            meta = dict(part=name, id=r["id"], source=r["source"])
            audit.append(dict(**meta, **check))
            choices.append(dict(**meta, paths=paths))
            for key, seq in paths.items():
                m = measurement(r, f, seq)
                if key in [
                    "old",
                    "strict",
                    "greedy",
                    "expanded",
                    "no_flow",
                    "local",
                    "direct",
                    "step",
                    "shuffled",
                ]:
                    assert m["lost_words"] == 0 and m["unique"] == m["words_2"]
                if key in ["fold", "matched", "capped"]:
                    assert m["unique"] <= 224
                if key == "matched":
                    assert m["unique"] <= sum(f["lens"][paths["strict"][2]])
                for view in seq:
                    assert all(
                        r["offsets"][a] + len(r["sentences"][a]) <= r["offsets"][b]
                        for a, b in zip(view, view[1:], strict=False)
                    )
                data.append(dict(**meta, method=key, **m))
            if (i + 1) % 32 == 0:
                print(name, i + 1, round(time.perf_counter() - t0, 1), flush=True)
        write(name + "_rows", data)
        write(name + "_audit", audit)
        (RESULTS / f"{name}_plans.json").write_bytes(
            orjson.dumps(choices, option=orjson.OPT_SERIALIZE_NUMPY)
        )


def summary():
    d = pd.concat([pd.read_csv(RESULTS / f"{part}_rows.csv") for part in AUDIT], ignore_index=True)
    rows = []
    pairs = []
    for group in ["all", *AUDIT, *sorted(d.source.unique())]:
        part = d if group == "all" else d[(d.part == group) | (d.source == group)]
        bundle = {
            k: v.set_index("id").drop(columns=["part", "source", "method"])
            for k, v in part.groupby("method", sort=False)
        }
        n = len(bundle["strict"])
        for method, a in bundle.items():
            assert a.index.equals(bundle["strict"].index) and not a.index.duplicated().any()
            rows.append(dict(group=group, method=method, n=n, **a.mean().to_dict()))
            if group == "all":
                print(
                    method,
                    *[round(x, 6) for x in a[["macro", *EXACT, "unique", "lost_words"]].mean()],
                    flush=True,
                )
        configs = {
            "strict": [
                "old",
                "old_free",
                "old_same_free",
                "expanded",
                "expanded_free",
                "free",
                "same_free",
                "local",
                "no_flow",
                "step",
                "direct",
                "shuffled",
                "greedy",
                "matched",
                "fold",
                "capped",
            ],
            "fold": ["capped", "strict", "free", "same_free", "old_free", "matched"],
            "field_only": ["step_only", "local_only", "shuffled_only", "direct_only"],
            "local": ["old", "old_free", "expanded", "local_free"],
            "free": ["old_free", "local_free"],
            "oracle": ["oracle_free"],
        }
        for k, controls in configs.items():
            for control in controls:
                delta = bundle[k] - bundle[control]
                for metric in ["macro", *EXACT, "unique", "lost_words", "r2"]:
                    values = delta[metric].to_numpy()
                    if np.ptp(values) < 1.0e-13:
                        q, lwr, u = [float(values.mean())] * 3
                    else:
                        q, lwr, u = bootstrap(values, np.arange(n), n=2500)
                    pairs.append(
                        dict(
                            group=group,
                            method=k,
                            control=control,
                            n=n,
                            metric=metric,
                            delta=q,
                            lo=lwr,
                            hi=u,
                        )
                    )
    write("article_all", rows)
    write("article_all_diff", pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("jobs", nargs="+", choices=["select", "run", "summary", *AUDIT])
    p.add_argument("--wait", action="store_true")
    args = p.parse_args()
    for job in args.jobs:
        if job == "select":
            select(args.wait)
        elif job == "summary":
            summary()
        else:
            run(AUDIT if job == "run" else [job], args.wait)
