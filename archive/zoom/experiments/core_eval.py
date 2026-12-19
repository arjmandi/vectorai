"""Protect the identical highest-scoring original phrase in each selected source sentence."""

import json
import sys
import time
from collections import defaultdict

import numpy as np

from src.cores import earned, identify, plan
from src.word_graph import FREQUENT, STRIP

from .accounts_data import CAPS, HOME, books, refs
from .accounts_eval import summarize
from .common import bootstrap, write
from .phrase_eval import outcome
from .phrase_policy import aims, estimates, settings
from .scope_eval import rules

WIDTHS = (1, 3, 5, 8)
CONTROL = (
    "graph_strict",
    "graph_all2",
    "graph_sentence2",
    "all_exact",
    "all_greedy",
    "all_longest",
)


def panel(doc, old, z, goals):
    scope = rules(doc)[2]["all"]
    data = {k: old[k] for k in CONTROL}
    plans = {}
    charges = {}
    for width in WIDTHS:
        blocks = []
        for j, cfg in enumerate(goals):
            visible = old["graph_strict"][j]
            u, g = cfg.scores(z[:, j])
            blocks.append(identify(doc.words, visible, u, g, width))
        plans[width] = blocks
        for mode in ("retain", "predict"):
            name = mode + str(width)
            prev = []
            path = []
            costs = []
            for j, (cfg, cap) in enumerate(zip(goals, CAPS, strict=True)):
                u, g = cfg.scores(z[:, j])
                orig = old["graph_strict"][j] if mode == "retain" else None
                tick = time.perf_counter_ns()
                choice = plan(
                    scope,
                    blocks[j],
                    u,
                    g,
                    cap,
                    cfg.runs,
                    cfg.least,
                    cfg.fee,
                    cfg.target,
                    required=prev,
                    original=orig,
                )
                costs.append(
                    [
                        (time.perf_counter_ns() - tick) * 1.0e-6,
                        choice.states,
                        choice.shortcut != "path",
                    ]
                )
                prev = choice.ids
                path.append(prev)
            data[name] = path
            charges[name] = costs
    return data, plans, charges


def stats(doc, before, after, anchored, width):
    content = np.asarray(
        [
            bool(s) and len(s) > 2 and s not in FREQUENT
            for s in map(lambda t: STRIP.sub("", t.lower()), doc.body.split())
        ]
    )
    rows = []
    for old, new, anchors in zip(before, after, anchored, strict=True):
        hits = earned(anchors, new)
        eligible = [(a, b) for a, b in anchors if b - a >= width]
        meaningful = [(a, b) for a, b in anchors if content[a:b].any()]
        oldlex = [x for x in old if content[x]]
        rows.append(
            [
                len(anchors),
                hits,
                hits / max(1, len(anchors)),
                int(hits == len(anchors)),
                len(eligible),
                earned(eligible, new),
                int(all(b - a >= width for a, b in anchors)),
                len(meaningful),
                earned(meaningful, new),
                len(oldlex),
                len(set(oldlex) & set(new)),
                len(set(old) & set(new)) / max(1, len(old)),
            ]
        )
    return np.array(rows, float)


def run(split):
    docs = books(split)
    targets = refs(split)
    predictions = estimates(split, "graph")
    base = json.loads((HOME / f"witness-{split}.json").read_bytes())
    goals = aims(settings("graph"), "2")
    records = defaultdict(list)
    forecast = defaultdict(list)
    times = defaultdict(list)
    addresses = []
    source = []
    tick = time.perf_counter()
    for i, doc in enumerate(docs):
        choices, anchors, timing = panel(doc, base[i], predictions[i], goals)
        addresses.append({k: choices[k] for k in timing})
        v, notes, text = outcome(doc, choices, targets[i])
        for k, r in v.items():
            forecast[k].append(r)
            if k != "graph_strict":
                assert not notes[k][:, 3].any()
            if k in timing:
                times[k].append(timing[k])
            for w in WIDTHS:
                if k in CONTROL or k.endswith(str(w)):
                    records[k, w].append(
                        stats(doc, choices["graph_strict"], choices[k], anchors[w], w)
                    )
        source.append([text[k] for k in choices])
        if i % 50 == 0:
            print(split, i, round(time.perf_counter() - tick, 2), flush=True)
    (HOME / f"cores-{split}.json").write_text(json.dumps(addresses))
    estimates0 = {k: np.stack(x) for k, x in forecast.items()}
    summarize(
        estimates0,
        "core_" + split,
        ["predict3", "retain3", "predict5", "retain5"],
        list(estimates0),
    )
    detail = []
    diff = []
    for level, tag in enumerate(["tiny", "short"]):
        use = np.array([bool(t[level]) for t in targets])
        metrics = [
            "subjects",
            "kept",
            "core_recall",
            "all_cores",
            "wide",
            "wide_kept",
            "all_wide",
            "content",
            "content_kept",
            "words",
            "words_kept",
            "word_recall",
        ]
        vals = {k: np.stack(x)[use, level] for k, x in records.items()}
        for (k, w), v in vals.items():
            row = dict(
                method=k,
                width=w,
                level=tag,
                n=len(v),
                **dict(zip(metrics, v.mean(0), strict=True)),
                lost=(v[:, 3] == 0).sum(),
                wide_rate=v[:, 5].sum() / max(1.0, v[:, 4].sum()),
                content_rate=v[:, 8].sum() / max(1.0, v[:, 7].sum()),
                retained_content=v[:, 10].sum() / max(1.0, v[:, 9].sum()),
            )
            detail.append(row)
            for ref in ["predict" + str(w), "retain" + str(w)]:
                if k == ref:
                    continue
                for m in ["core_recall", "all_cores", "word_recall"]:
                    j = metrics.index(m)
                    delta, lo, hi = bootstrap(
                        vals[ref, w][:, j] - v[:, j], np.arange(len(v)), n=3000
                    )
                    diff.append(
                        dict(
                            method=ref,
                            baseline=k,
                            width=w,
                            level=tag,
                            metric=m,
                            delta=delta,
                            lo=lo,
                            hi=hi,
                        )
                    )
    write("core_" + split + "_kept", detail)
    write("core_" + split + "_paired", diff)
    clocks = []
    for k, data in times.items():
        for j, tag in enumerate(["tiny", "short"]):
            s = np.stack(data)[:, j]
            clocks.append(
                dict(
                    method=k,
                    level=tag,
                    n=len(s),
                    shortcut=s[:, 2].mean(),
                    max_visits=s[:, 1].max(),
                    seconds=s[:, 0].sum() / 1000,
                    median_ms=np.median(s[:, 0]),
                    p95_ms=np.quantile(s[:, 0], 0.95),
                )
            )
    write("core_" + split + "_time", clocks)
    np.savez_compressed(HOME / f"core_{split}.npz", **estimates0)
    if split == "test":
        existing = json.loads((HOME / "accounts_texts.json").read_bytes())
        valid = [z for z, r in zip(source, targets, strict=True) if any(r)]
        assert len(valid) == len(existing["output"])
        existing["arms"] += list(choices)
        for t, v in zip(existing["output"], valid, strict=True):
            t += v
        (HOME / "core_texts.json").write_text(json.dumps(existing))


if __name__ == "__main__":
    for split in sys.argv[1:]:
        run(split)
