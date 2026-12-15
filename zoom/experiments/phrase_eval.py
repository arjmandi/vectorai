"""Frozen address-level writer comparisons on two lengths of expert condensations."""

import argparse
import json
import re
import time
from collections import defaultdict

import numpy as np

from src.excerpts import ribbon
from src.word_graph import STRIP

from .accounts_data import CAPS, HOME, books, refs
from .accounts_eval import summarize
from .accounts_metrics import calc, normalize, rouge
from .common import write
from .phrase_inputs import P, expose, tokens
from .phrase_policy import aims, estimates, paths, sentence_ids, settings

# A conservative mechanical warning. Presence in the same sentence does not imply
# logical scope, so this never certifies factuality or automatically rewrites a quote.
CAUTION = set(
    "not no never neither unless only without except pending still alleged allegedly alleges claimed claims disputed denied denies failed however although".split()
)


def render(doc, span, choice):
    return [" ".join(x["text"] for x in expose(doc, u, span)) for u in choice]


def outcome(doc, z, ref):
    spans = tokens(doc)
    t = doc.body.split()
    counts = len(t)
    notice = np.array([STRIP.sub("", word.lower()) in CAUTION for word in t], bool)
    number = np.array([bool(re.search(r"\d", word)) for word in t], bool)
    result = {}
    notes = {}
    texts = {}
    cache = [{}, {}]
    for name, pair in z.items():
        required = set(pair[0])
        last = set(pair[1])
        hidden = len(required - last)
        if not name.endswith("_free"):
            assert hidden == 0
        row = []
        meta = []
        stored = []
        for j, ids in enumerate(pair):
            key = tuple(ids)
            if key not in cache[j]:
                visible = np.zeros(counts, bool)
                visible[ids] = True
                fragments = expose(doc, ids, spans)
                actual = " ".join(x["text"] for x in fragments)
                assert [t[i] for i in ids] == actual.split() and len(ids) <= CAPS[j]
                more = sentence_ids(doc, ids)
                expanded = np.zeros(counts, bool)
                expanded[more] = True
                full = " ".join(t[i] for i in more)
                near = np.zeros(len(t), bool)
                for distance in [1, 2, 3]:
                    near[:-distance] |= visible[distance:]
                    near[distance:] |= visible[:-distance]
                caution = notice & ~visible & expanded
                costs = [len(fragment["text"].split()) for fragment in fragments]
                stats = calc(actual, ref[j]) if ref[j] else [np.nan] * 12
                base = rouge(normalize(full), normalize(ref[j])) if ref[j] else np.nan
                extra = [len(ids), len(fragments), len(ids), not bool(ids)]
                diagnostic = [
                    len(more),
                    base,
                    min(costs, default=0),
                    caution.any(),
                    (caution & near).any(),
                    (number & expanded & ~visible).any(),
                    len(more) > CAPS[j],
                    len(more) == len(ids),
                ]
                cache[j][key] = (stats + extra, diagnostic, actual)
            values, diag, view = cache[j][key]
            row.append(values + [hidden, hidden > 0, len(required | last)])
            meta.append(diag)
            stored.append(view)
        result[name] = np.asarray(row, float)
        notes[name] = np.asarray(meta, float)
        texts[name] = stored
    return result, notes, texts


def evaluate(split):
    reading = books(split)
    targets = refs(split)
    chosen = [{} for _ in reading]
    timing = []
    for arm, mode in [
        ("local", "full"),
        ("direct", "full"),
        ("graph", "full"),
        ("graph", "shuffle"),
        ("graph", "step"),
    ]:
        cfg = settings(arm)
        label = arm if mode == "full" else mode
        tick = time.perf_counter()
        data = estimates(split, arm, mode)
        for i, z in enumerate(data):
            if mode == "full":
                p = paths(z, cfg, extra=True)
                if arm != "graph":
                    p = {k: v for k, v in p.items() if k in ["strict", "free", "prefix", "runs1"]}
            else:
                p = {"strict": [v[0] for v in ribbon(z, aims(cfg))]}
            if arm != "graph":
                p["same"] = [v[0] for v in ribbon(z, aims(settings("graph")))]
            for k, v in p.items():
                chosen[i][label + "_" + k] = v
        print("planned", label, time.perf_counter() - tick, flush=True)
        timing.append(
            dict(model=label, n=len(data), conditions=len(p), seconds=time.perf_counter() - tick)
        )
    write(f"phrase_{split}_decisions", timing)
    (P / f"addresses-{split}.json").write_text(json.dumps(chosen))
    collected = defaultdict(list)
    diagnostics = defaultdict(list)
    extra = []
    arm_names = [
        "local_strict",
        "direct_strict",
        "graph_strict",
        "graph_free",
        "graph_runs1",
        "graph_runs3",
        "graph_prefix",
        "graph_marginal",
        "graph_word",
        "shuffle_strict",
        "step_strict",
    ]
    for doc, choices, y in zip(reading, chosen, targets, strict=True):
        sums, notes, rendered = outcome(doc, choices, y)
        extra.append({k: rendered[k] for k in arm_names})
        for k, r in sums.items():
            collected[k].append(r)
            diagnostics[k].append(notes[k])
    (HOME / f"new-views-{split}.json").write_text(json.dumps(extra))
    records = []
    labels = [
        "opened",
        "expanded_L",
        "min_fragment",
        "missing_qualifier",
        "nearby_missing",
        "missing_number",
        "over_cap",
        "whole",
    ]
    for k, data in diagnostics.items():
        z = np.stack(data)
        for j, level in enumerate(["tiny", "short"]):
            select = np.isfinite(z[:, j, 1])
            x = z[select, j]
            records.append(
                dict(method=k, level=level, n=len(x), **dict(zip(labels, x.mean(0), strict=True)))
            )
    write(f"phrase_{split}_context", records)
    values = {k: np.stack(x) for k, x in collected.items()}
    with np.load(HOME / f"accounts_{split}.npz") as f:
        for k in [
            "lead",
            "front",
            "single",
            "hierarchy",
            "joint",
            "lock",
            "rank",
            "rank_free",
            "free_levels",
        ]:
            values[k] = f[k]
    summarize(
        values,
        f"phrase_{split}",
        [
            "graph_strict",
            "direct_strict",
            "local_strict",
            "graph_prefix",
            "graph_runs1",
            "graph_runs3",
        ],
        list(values),
    )
    np.savez_compressed(HOME / f"accounts_extra_{split}.npz", **{k: values[k] for k in arm_names})


def algorithm(split, repeats=3):
    cfg = settings("graph")
    make = aims(cfg)
    print("algorithm", make, flush=True)
    data = estimates(split, "graph")
    rng = np.random.default_rng(7441)
    times = np.zeros((len(data), 3, repeats))
    answer = np.zeros((len(data), 3, 2, 7))
    marks = {"small": 0, "large": 0}
    for method in range(3):
        ribbon(data[0], make, algorithm=method)
    for i, z in enumerate(data):
        for r in range(repeats):
            history = {}
            for method in rng.permutation(3):
                tick = time.perf_counter()
                pair = ribbon(z, make, algorithm=int(method))
                times[i, method, r] = time.perf_counter() - tick
                history[method] = pair
            if r:
                continue
            for j in range(2):
                direct = history[0][j]
                for m, dec in history.items():
                    ids, val, probes, work, cert, residual, gap = dec[j]
                    different = ids != direct[0]
                    if j == 0 or history[0][0][0] == dec[0][0]:
                        assert abs(val - direct[1]) < 1.0e-8
                    answer[i, m, j] = [
                        probes,
                        work,
                        cert,
                        different,
                        abs(val - direct[1]),
                        residual,
                        gap,
                    ]
            marks["small"] += len(z)
            marks["large"] += 1
    table = []
    for m, key in enumerate(["direct", "price_only", "pruned"]):
        for j, level in enumerate(["tiny", "short"]):
            x = answer[:, m, j]
            table.append(
                dict(
                    method=key,
                    level=level,
                    n=len(data),
                    mean_price_checks=x[:, 0].mean(),
                    mean_states=x[:, 1].mean(),
                    closed=x[:, 2].mean(),
                    changes=int(x[:, 3].sum()),
                    max_delta=x[:, 4].max(),
                    max_residual=x[:, 5].max(),
                    presolve_gap=x[:, 6].mean(),
                )
            )
    write(f"phrase_{split}_checks", table)
    costs = []
    resamples = rng.multinomial(len(data), np.full(len(data), 1.0 / len(data)), size=4000)
    full = times.mean(2)
    for m, key in enumerate(["direct", "price_only", "pruned"]):
        v = full[:, m]
        t = (resamples @ full[:, 0]) / (resamples @ v)
        a, b = np.quantile(t, [0.025, 0.975])
        costs.append(
            dict(
                method=key,
                n=len(data),
                words=marks["small"],
                repeats=repeats,
                seconds=v.sum(),
                median_us=np.median(v) * 1.0e6,
                p95_us=np.quantile(v, 0.95) * 1.0e6,
                ratio=full[:, 0].sum() / v.sum(),
                lo=a,
                hi=b,
            )
        )
    write(f"phrase_{split}_time", costs)
    np.savez_compressed(P / f"timing-{split}.npz", times=times, checks=answer)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["dev", "test"])
    p.add_argument("--bench", action="store_true")
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    if a.bench:
        algorithm(a.split, a.repeats)
    else:
        evaluate(a.split)
