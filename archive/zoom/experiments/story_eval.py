"""Aggregate independent views within book first. Save only metrics and IDs in results/."""

import json
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.story_signals import content

from .common import write
from .story_data import HOME, ids
from .story_select import FORMULA, LIMITS, Story

QUALITY = ["r1", "r2", "rougeL", "content", "pairs", "words", "runs", "lost", "opened", "blank"]
PUBLIC = [
    "lead",
    "timeline",
    "central",
    "free",
    "direct",
    "special",
    "mmr",
    "local",
    "flow",
    "combined",
    "order",
]
FIELDS = ["order", "combined", "flow", "local", "no_bonus", "no_link"]


def exact(a, b):
    if not a or not b:
        return 0.0
    return 2 * sum((Counter(a) & Counter(b)).values()) / (len(a) + len(b))


def items(seq):
    return list(zip(seq, seq[1:], strict=False))


def metric(pred, ref):
    a, b = [tuple(t for t in s if content(t)) for s in [pred, ref]]
    return [
        exact(pred, ref),
        exact(items(pred), items(ref)),
        exact(a, b),
        exact(items(a), items(b)),
    ]


def measurements(d, config, cache, output, split, tag):
    started = time.perf_counter()
    views = d.paths(**config, audit=True)
    time_s = time.perf_counter() - started
    rows = []
    source = []
    task = 0
    chapter = 0
    claimed = set()
    for pos, path in enumerate(views):
        axis = "chapter" if pos else "book"
        a, b = d.ranges[pos]
        shown = set()
        seen = set()
        panes = []
        for j, (cap, selection) in enumerate(zip(LIMITS[axis], path, strict=True)):
            keep = set(selection)
            assert all(a <= i < b for i in selection) and len(keep) == len(selection)
            lost = shown - keep
            if config["how"] not in ("free", "special", "mmr", "field_free"):
                assert not lost
            key = pos, tuple(selection)
            if key not in cache:
                parts = d.ed.excerpts(selection)
                text = " ".join(x["text"] for x in parts)
                y = tuple(t for i in selection for t in d.tokens[i])
                assert len(text.split()) == d.cost[selection].sum() <= cap
                vals = np.mean([metric(y, ref) for ref in d.refs[pos]], 0)
                cache[key] = (d.matches(pos, selection), vals, len(parts), text)
            q, vals, runs, text = cache[key]
            if tag in PUBLIC:
                panes.append(text)
            seen |= keep
            words = d.cost[selection].sum()
            rec = dict(
                method=tag,
                book=d.bid,
                axis=axis,
                branch=pos,
                slot=j,
                limit=cap,
                rougeL=q,
                r1=vals[0],
                r2=vals[1],
                content=vals[2],
                pairs=vals[3],
                words=words,
                runs=runs,
                lost=d.cost[list(lost)].sum(),
                opened=d.cost[list(seen)].sum(),
                blank=int(words == 0),
            )
            if pos:
                parent = {i for i in views[0][j] if a <= i < b}
                projected = [i for i in views[0][j] if i in parent]
                if config["how"] == "field":
                    assert (parent <= keep or keep <= parent) and len(projected) == len(parent)
                rec.update(
                    inherited=d.cost[list(parent)].sum(),
                    conflict=int(bool(parent - keep)),
                    extra=d.cost[list(parent - keep)].sum(),
                    overflow=max(0, d.cost[list(parent | keep)].sum() - cap),
                )
                chapter += 1
                claimed |= keep
            rows.append(rec)
        task += 1
        source.append(panes)
    if tag in PUBLIC:
        output[tag] = source
    return rows, dict(
        method=tag,
        book=d.bid,
        requests=task,
        branch_views=chapter,
        covered_sentences=len(claimed),
        seconds=time_s,
    )


def configs():
    z = json.loads(FORMULA.read_bytes())
    cfg = z["order"]["cfg"]
    return {
        **z,
        **{
            k: dict(cfg=cfg, how=k)
            for k in ("lead", "timeline", "central", "field_free", "field_fill")
        },
        "exact_scores": dict(cfg=cfg, how="direct"),
        "removed_links": dict(cfg={**cfg, "cohere": 0.0}, how="field"),
        "removed_bonus": dict(cfg={**cfg, "breadth": 0.0, "spread": 0.0}, how="field"),
        "removed_both": dict(
            cfg={**cfg, "breadth": 0.0, "spread": 0.0, "cohere": 0.0}, how="field"
        ),
        "replaced_features": dict(
            cfg={**cfg, "arm": "local" if cfg["arm"] == "flow" else "flow"}, how="field"
        ),
    }


def evaluate(split):
    rows = []
    times = []
    start = time.perf_counter()
    for i, bid in enumerate(ids(split)):
        d = Story(split, bid)
        cache = {}
        pages = {}
        for name, cfg in configs().items():
            records, clock = measurements(d, cfg, cache, pages, split, name)
            rows.extend(records)
            times.append(clock)
        pages["source"] = [[" ".join(d.units[a:b])] for a, b in d.ranges]
        (HOME / f"{split}-{bid}-views.json").write_text(json.dumps(pages, ensure_ascii=False))
        print(
            split,
            i,
            bid,
            len(d.ranges),
            len(cache),
            round(time.perf_counter() - start, 1),
            flush=True,
        )
    write(f"story_{split}_time", times)
    # Chapter columns do not apply at root level. Collect missing keys explicitly.
    pd.DataFrame.from_records(rows).to_csv(RESULTS / f"story_{split}_views.csv", index=False)


def summary(frame, metrics, primary, root, rounds=5000):
    """Average length levels, then requests per title and finally paired books."""
    table = []
    differences = []
    rng = np.random.default_rng(257246)
    for axis, one in frame.groupby("axis", sort=False):
        for slot in [-1, 0, 1, 2]:
            here = one if slot < 0 else one[one.slot == slot]
            values = here.groupby(["book", "method"], sort=True)[metrics].mean()
            groups = sorted(set(here.book))
            methods = sorted(set(here.method))
            y = values.to_numpy().reshape(len(groups), len(methods), -1)
            assert len(y) > 1 and np.isfinite(y).all()
            mean = y.mean(0)
            n = len(y)
            w = rng.multinomial(n, np.full(n, 1 / n), size=rounds).astype("d") / n
            z = (w @ y.reshape(n, -1)).reshape(rounds, *mean.shape)
            info = dict(
                axis=axis,
                slot=slot,
                books=n,
                requests=here[["book", "branch"]].drop_duplicates().shape[0],
            )
            for i, key in enumerate(methods):
                table.append(dict(method=key, **info, **dict(zip(metrics, mean[i], strict=True))))
                for t in primary:
                    if t not in methods or t == key:
                        continue
                    j = methods.index(t)
                    lo, hi = np.quantile(z[:, j] - z[:, i], [0.025, 0.975], axis=0)
                    for k, metric0 in enumerate(metrics):
                        differences.append(
                            dict(
                                method=t,
                                baseline=key,
                                **info,
                                metric=metric0,
                                delta=mean[j, k] - mean[i, k],
                                lo=lo[k],
                                hi=hi[k],
                            )
                        )
    write(root, table)
    write(root + "_diff", differences)


def summarize(split):
    root = f"story_{split}"
    d = pd.read_csv(RESULTS / (root + "_views.csv"))
    summary(d, QUALITY, ["order", "combined", "flow", "field_fill", "field_free"], root)
    chapter = d[d.axis == "chapter"]
    summary(chapter, ["inherited", "conflict", "extra", "overflow"], ["order"], root + "_chapter")
    a = pd.read_csv(RESULTS / (root + ".csv"))
    for axis in ["book", "chapter"]:
        sub = a[(a.axis == axis) & (a.slot == -1)]
        print(
            sub.sort_values("rougeL", ascending=False)[
                ["method", "rougeL", "content", "words", "lost"]
            ].to_string(index=False),
            flush=True,
        )


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job.startswith("summary-"):
            summarize(job.split("-")[1])
        else:
            evaluate(job)
            summarize(job)
