"""Test one set of frozen book-recognition laws and track reversals at every scale."""

import json
import sys
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.landmarks import LIMITS
from src.surprise import Batch, Chosen, Recipe

from .address_data import Estimate
from .address_select import Questions, ranking
from .common import bootstrap, write
from .story_data import ids
from .surprise_select import CONFIG, assess


def laws():
    cfg = {k: Recipe(**v) for k, v in json.loads(CONFIG.read_bytes()).items()}
    cfg.update(
        odds=Recipe("information", "odds", "binary", 0, "bernoulli"),
        classic=Recipe("tfidf", "tfidf", "log", 0, "cosine"),
        fixed=Recipe(),
        omit=replace(cfg["average"], norm="raw"),
        uncentered=replace(cfg["average"], center=0),
        tf_order=replace(cfg["average"], admit="tfidf"),
        bm_order=replace(cfg["average"], admit="bm"),
        positive=replace(cfg["average"], admit="positive"),
        standard=Recipe(cfg["average"].admit, "tfidf", "log", 0, "cosine"),
    )
    return cfg


def compute(split, trim):
    source = "address_" + split + ("_short" if trim else "")
    table = source.replace("address_", "recognition_")
    control = pd.read_csv(RESULTS / (source + "_chapter.csv"))
    model = Estimate()
    rows = []
    t0 = time.perf_counter()
    for bid in ids(split):
        z = Questions(split, bid, model, trim)
        if z.n < 2:
            continue
        w = Chosen(z.d, z.pred)
        e = Batch(w, z.q)
        for tag, policy in laws().items():
            y = e.solve(policy)
            hit = assess(y, z.correct)
            r = w.ranks(policy.admit)
            for k, cap in enumerate(LIMITS):
                top, mrr = ranking(y[k], z.correct)
                assert np.array_equal(hit[k], top)
                keep = r <= (cap or len(r))
                read = z.queries["binary"] @ np.bincount(z.d.keys[keep], minlength=len(z.d.index))
                rows.append(
                    dict(
                        book=int(bid),
                        method=tag,
                        cap=cap or 0,
                        n=len(z.correct),
                        chapters=z.n,
                        top=z.weights @ top,
                        rr=z.weights @ mrr,
                        ops=z.weights @ read,
                        entries=keep.sum() / z.n,
                        fraction=keep.mean(),
                        gain=int((top > hit[0 if not k else k - 1]).sum()),
                        loss=int((top < hit[0 if not k else k - 1]).sum()),
                        down_from_64=int((top < hit[2]).sum()),
                        up_from_64=int((top > hit[2]).sum()),
                    )
                )
        print(split, bid, z.n, len(z.correct), round(time.perf_counter() - t0, 1), flush=True)
        del e, w, z
    write(table + "_books", rows)
    raw = pd.DataFrame(rows)
    old = (
        control.groupby(["book", "cap", "method"])[["top", "rr", "operations"]].mean().reset_index()
    )
    old["book"] = old.book.astype(int)
    original = old.pivot(index=["book", "cap"], columns="method", values="top")
    actual = raw.pivot(index=["book", "cap"], columns="method", values="top")
    # Equivalent formulas can differ in exact tie decisions at the last binary bit.
    for ref, tag in [("tfidf", "classic"), ("learned", "fixed")]:
        diff = (original[ref] - actual[tag]).abs()
        if diff.max() > 0.00001:
            print(
                "roundoff comparison",
                ref,
                float(diff.max()),
                diff[diff > 0.00001].to_dict(),
                flush=True,
            )
    stats = []
    pairs = []
    for cap in [-1, 16, 32, 64, 144, 256, 512, 0]:
        if cap == -1:
            block = raw[raw.cap > 0].groupby(["book", "method"]).mean().reset_index()
            prior = old[old.cap > 0].groupby(["book", "method"]).mean().reset_index()
        else:
            block = raw[raw.cap == cap]
            prior = old[old.cap == cap]
        records = block.groupby("method")
        for tag, s in records:
            stats.append(
                dict(
                    cap=cap,
                    method=tag,
                    books=len(s),
                    prompts=int(s.n.sum()),
                    top=s.top.mean(),
                    rr=s.rr.mean(),
                    ops=s.ops.mean(),
                    entries=s.entries.mean(),
                    fraction=s.fraction.mean(),
                    lost_64=s.down_from_64.sum() if cap != -1 else 0,
                    gained_64=s.up_from_64.sum() if cap != -1 else 0,
                )
            )
        y = block.pivot(index="book", columns="method", values="top")
        competing = prior.pivot(index="book", columns="method", values="top")
        full = old[old.cap == 0].pivot(index="book", columns="method", values="top")
        controls = {
            tag: y[tag]
            for tag in [
                "odds",
                "fixed",
                "tf_order",
                "bm_order",
                "standard",
                "omit",
                "uncentered",
                "positive",
            ]
        }
        controls.update(
            {key: competing[key] for key in ["tfidf", "bm25", "learned", "admit_contrast"]}
        )
        controls.update(
            {"entire_" + key: full[key] for key in ["tfidf", "likelihood", "characters", "learned"]}
        )
        controls["stop_64"] = actual.xs(64, level="cap")["average"]
        for tag in ("average", "k64", "k144", "all", "stable"):
            for key, base in controls.items():
                diff = y[tag] - base
                assert len(diff) == len(base) and np.isfinite(diff).all()
                value, low, high = bootstrap(diff.to_numpy(), diff.index, 5000)
                pairs.append(
                    dict(
                        cap=cap,
                        method=tag,
                        baseline=key,
                        top=y[tag].mean(),
                        control=base.mean(),
                        delta=value,
                        lo=low,
                        hi=high,
                        wins=int((diff > 1e-10).sum()),
                        losses=int((diff < -1e-10).sum()),
                    )
                )
    write(table, stats)
    write(table + "_diff", pairs)
    print(
        pd.DataFrame(stats).pivot(index="method", columns="cap", values="top").round(4), flush=True
    )


if __name__ == "__main__":
    for job in sys.argv[1:]:
        compute(job.split("_")[0], 24 if job.endswith("_short") else 0)
