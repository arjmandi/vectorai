"""Choose answer-scoring coefficients on tune, then keep the same costs on every split."""

import argparse
import json
from itertools import product

import numpy as np

from src.data import OUT
from src.selective import best, proposed, statistic, take

from .aperture_eval import Data
from .challenge import Panel
from .common import bootstrap, write
from .pointer_eval import response
from .slim_setup import CANDIDATES, HOME

LABELS = ["em", "f1", "hit", "grounded"]
KINDS = ("evidence", "margin", "peak", "joint", "log", "gap")
GAINS = (0.0, 1.0, 2.0)
WEIGHTS = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0)
DEPTHS = (1, 2, 4, 8)


def file(tag):
    return OUT / f"slim_{tag}.json"


def small(panel, tag):
    split = panel.split
    folder = HOME / tag
    t = panel.t
    path = folder / (split + ".npz")
    with np.load(path) as a:
        assert np.array_equal(a["ids"], t.ids) and np.array_equal(a["rows"], t.rows)
        raw = a["raw"].astype(float)
    store = folder / (split + "-merit.npz")
    if not store.exists():
        d = Data(split, "main")
        y = response(d, t.data, raw, t.rows)
        query = np.diff(d.qp)[t.rows]
        tokens = np.minimum(384, np.diff(d.dp)[t.ids] + query[:, None] + 3)
        assert np.array_equal(tokens, raw[:, :, 8] + query[:, None] + 3)
        np.savez(store, query=query, values=y, tokens=tokens, indices=raw[:, :, :2], ids=t.ids)
    with np.load(store) as v:
        assert np.array_equal(t.ids, v["ids"]) and np.array_equal(v["indices"], raw[:, :, :2])
        return raw, v["values"], v["tokens"], v["query"]


def explore(panel, tag):
    raw, y, tokens, _ = small(panel, tag)
    t = panel.t
    table = []
    for gain in GAINS:
        idx, b = proposed(t.p, panel.pointers, gain)
        vals = take(y, idx)
        reads = take(tokens, idx).cumsum(1)
        z = take(raw, idx)
        for kind, weight in product(KINDS, WEIGHTS):
            a = b + weight * statistic(z, kind)
            for k in DEPTHS:
                if k == 1 and (kind != KINDS[0] or weight != 0):
                    continue
                winner = a[:, :k].argmax(1)
                m = vals[t.i, winner].mean(0)
                table.append(
                    dict(
                        tag=tag,
                        k=k,
                        gain=gain,
                        kind=kind,
                        weight=weight,
                        score=m[1] + 0.5 * m[2],
                        **dict(zip(LABELS, m, strict=True)),
                        tokens=reads[:, k - 1].mean(),
                    )
                )
    write(f"slim_{tag}_grid", table)
    rules = {}
    for k in DEPTHS:
        for name, weights in [("direct", (0.0,)), ("location", (1.0, 2.0))]:
            subset = [z for z in table if z["gain"] in weights and z["k"] == k]
            z = max(subset, key=lambda r: r["score"])
            rules[f"{name}_{k}"] = {key: z[key] for key in ("k", "gain", "kind", "weight")}
    file(tag).write_text(json.dumps(rules, indent=2, sort_keys=True) + "\n")
    return rules


def evaluate(panel, tag, settings):
    t = panel.t
    raw, y, tokens, _ = small(panel, tag)
    main = panel.base["fixed8"][0]
    table = []
    for name, cfg in settings.items():
        k = cfg["k"]
        idx, b = proposed(t.p, panel.pointers, cfg["gain"])
        ids = idx[:, :k]
        z = take(raw, ids)
        loc = best(b, z, cfg["kind"], cfg["weight"])
        yhat = y[t.i, ids[t.i, loc]]
        reach = take(t.hit, ids).max(1)
        target = take(t.hit * y[:, :, 1], ids).max(1)
        charge = take(tokens, ids)
        row = dict(
            tag=tag,
            method=name,
            n=len(t.i),
            **cfg,
            **dict(zip(LABELS, yhat.mean(0), strict=True)),
            tokens=charge.sum(1).mean(),
            available=reach.mean(),
            oracle_f1=target.sum() / max(reach.sum(), 1),
            large_f1=main[:, 1].mean(),
            large_hit=main[:, 2].mean(),
        )
        for j, key in ((1, "f1"), (2, "hit")):
            delta, low, high = bootstrap(yhat[:, j] - main[:, j], t.cluster)
            row.update({key + "_delta": delta, key + "_lo": low, key + "_hi": high})
        table.append(row)
    return table


def run(tags, splits):
    for split in splits:
        panel = Panel(split, "main")
        table = []
        for tag in tags:
            cfg = explore(panel, tag) if split == "tune" else json.loads(file(tag).read_bytes())
            stats = evaluate(panel, tag, cfg)
            table.extend(stats)
            print(split, tag, {r["method"]: round(r["f1"], 4) for r in stats}, flush=True)
        suffix = "" if tags == list(CANDIDATES) else "_" + "_".join(tags)
        write("slim_" + split + suffix, table)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("splits", nargs="+", choices=("tune", "check", "test", "adv"))
    p.add_argument("--tags", nargs="+", default=list(CANDIDATES))
    args = p.parse_args()
    run(args.tags, args.splits)
