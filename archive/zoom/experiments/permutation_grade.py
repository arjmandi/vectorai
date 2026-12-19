"""Separate order effects from matched-order cross-machine differences."""

import json
import sys

import numpy as np

from experiments.clause_inference import write
from experiments.clean_fetch import array, get, overlap
from experiments.clean_live import DIR
from experiments.clean_times import load, references
from src.clause_data import read
from src.clean_serve import additive
from src.clean_stat import facts, resample, summarize
from src.opinion_buy import order
from src.pack_permutation import arrange, consensus, difference


def shuffled(book, width):
    root = DIR / "permutation-test"
    cfg = json.loads((root / f"groups_{width}.json").read_bytes())
    arrange(cfg["schedule"], len(book), len(book.keys))
    n, d = book.ptr[-1], len(book.keys)
    u, v, z = np.full((n, d), np.nan), np.zeros((n, d), np.int8), np.empty((3, n, d), bool)
    times = []
    for i, ids in enumerate(order(book.text)):
        with np.load(root / f"rows_{width}_{i}.npz") as f:
            assert np.array_equal(f["ids"], ids)
            where = np.concatenate([np.arange(book.ptr[v], book.ptr[v + 1]) for v in ids])
            u[where], v[where], z[:, where] = f["u"], f["v"], f["z"]
            times.append(json.loads(f["bill"].item()))
    assert np.isfinite(u).all()
    assert np.array_equal(z, additive(book, u))
    cost = {
        k: sum(r[k] for r in times)
        for k in ("input_tokens", "passes", "groups", "windows", "documents", "seconds", "bytes")
    }
    guide = json.loads(get(f"used{width}"))
    for name in ("input_tokens", "passes", "groups", "windows"):
        cost["published_" + name] = sum(row[name] for row in guide)
    return (u, v, z), dict(width=width, setup=cfg["cold"], prepare=cfg["seconds"], **cost)


def run(widths):
    book = read("test")
    ans = book.marks(release=True)
    _, ordered = load(book)
    split = np.array([i["clean"] for i in overlap(book)], bool)
    checks = []
    for name, s, p, t in references(book, ans):
        if name == "batch17":
            continue
        checks.append(
            dict(
                test="ordered_reference",
                width=4 if name == "laya" else 0,
                name=name,
                **difference(book, (s, p, additive(book, s)), ordered[name], t),
            )
        )
    metrics = []
    diffs = []
    costs = []
    for width in widths:
        key = "laya" if width == 4 else "batch17"
        s, p, t = array("batch" + str(width), book, ans)
        new, times = shuffled(book, width)
        costs.append(times)
        original = ordered[key]
        checks.append(
            dict(
                test="shuffled_reference",
                width=width,
                name=key,
                **difference(book, (s, p, additive(book, s)), new, t),
            )
        )
        checks.append(
            dict(test="order_only", width=width, name=key, **difference(book, original, new, t))
        )
        u, v = consensus(original, new)
        combined = (u, v, additive(book, u))
        for group, idx in (("official", np.ones(len(book), bool)), ("clean", split)):
            samples = {}
            values = {}
            for mode, (s, p, z) in (
                ("ordered", original),
                ("shuffled", new),
                ("combined", combined),
            ):
                f = facts(book, ans, s, p, t, {"add": z})
                row = summarize(book, ans, s, idx, f)
                values[mode] = row
                metrics.append(dict(mode=mode, width=width, split=group, docs=idx.sum(), **row))
                samples[mode] = resample(book, ans, s, idx, f)
            for mode in ("shuffled", "combined"):
                for metric in (
                    "topic_ap",
                    "pair_ap",
                    "f1",
                    "signed",
                    "false",
                    "add",
                    "add_48",
                    "add_112",
                    "add_224",
                ):
                    low, high = np.quantile(
                        samples[mode][metric] - samples["ordered"][metric], [0.025, 0.975]
                    )
                    orig = values["ordered"][metric]
                    end = values[mode][metric]
                    diffs.append(
                        dict(
                            split=group,
                            width=width,
                            mode=mode,
                            metric=metric,
                            ordered=orig,
                            current=end,
                            delta=end - orig,
                            low=low,
                            high=high,
                        )
                    )
        print("checked", width, checks[-2]["crossings"], checks[-1]["crossings"], flush=True)
    suffix = "_partial" if len(widths) < 2 else ""
    for k, data in (("changes", checks), ("scores", metrics), ("work", costs), ("diff", diffs)):
        write("permutation_" + k + suffix, data)


if __name__ == "__main__":
    run([17] if "partial" in sys.argv else [4, 17])
