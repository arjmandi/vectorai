"""Can we keep the actual highlighted topics and the qualifications under a hard cap?"""

import json
import sys
import time
from collections import defaultdict

import numpy as np

from src.witness import closure, repair

from .accounts_data import CAPS, HOME, books, refs
from .accounts_eval import summarize
from .common import bootstrap, write
from .phrase_eval import outcome
from .phrase_policy import aims, settings
from .scope_eval import rules


def preserve(scope, lens, pair, goals, method):
    choices = []
    records = []
    for level, (old, g, b) in enumerate(zip(pair, goals, CAPS, strict=True)):
        required = choices[-1] if level else []
        t = time.perf_counter_ns()
        new, cost = repair(scope, lens, old, b, g.runs, g.least, required, method)
        elapsed = time.perf_counter_ns() - t
        choices.append(new)
        raw = closure(scope, old)
        records.append([len(raw), len(raw) <= b, cost, elapsed * 1.0e-6])
    return choices, records


def metric(doc, before, after):
    sid = np.repeat(np.arange(len(doc.words)), doc.words)
    scores = []
    for x, y in zip(before, after, strict=True):
        hits = set(x) & set(y)
        orig = len(np.unique(sid[x]))
        seen = len(np.unique(sid[list(hits)]))
        scores.append(
            [
                orig,
                seen,
                seen / max(1, orig),
                float(seen == orig),
                len(x),
                len(hits),
                len(hits) / max(len(x), 1),
                float(len(hits) == len(x)),
            ]
        )
    return np.array(scores)


def run(split):
    docs = books(split)
    targets = refs(split)
    base = json.loads((HOME / f"scope-{split}.json").read_bytes())
    goals = aims(settings("graph"), "2")
    records = defaultdict(list)
    forecast = defaultdict(list)
    audit = defaultdict(list)
    timings = defaultdict(list)
    addresses = []
    source = []
    choices = {}
    tick = time.perf_counter()
    for i, doc in enumerate(docs):
        orig = base[i]["graph_strict"]
        _, _, opt = rules(doc)
        choices = {
            k: base[i][k]
            for k in ["graph_strict", "graph_all2", "graph_around2", "graph_sentence2"]
        }
        for typ in ("all", "around"):
            for method in ["exact", "greedy", "longest"]:
                k = typ + "_" + method
                path, diag = preserve(opt[typ], doc.words, orig, goals, method)
                choices[k] = path
                timings[k].append(diag)
        addresses.append(choices)
        merits, notes, text = outcome(doc, choices, targets[i])
        for k, r in merits.items():
            records[k].append(metric(doc, orig, choices[k]))
            forecast[k].append(r)
            audit[k].append(notes[k])
            if k != "graph_strict":
                assert not notes[k][:, 3].any()
        source.append([text[k] for k in choices])
        if i % 150 == 0:
            print(split, i, round(time.perf_counter() - tick, 2), flush=True)
    (HOME / f"witness-{split}.json").write_text(json.dumps(addresses))
    estimates = {k: np.stack(x) for k, x in forecast.items()}
    summarize(estimates, "witness_" + split, ["all_exact", "around_exact"], list(estimates))
    detail = []
    diff = []
    for level, tag in enumerate(["tiny", "short"]):
        use = np.array([bool(t[level]) for t in targets])
        metrics = [
            "subjects",
            "kept",
            "subject_recall",
            "all_subjects",
            "original",
            "visible",
            "word_recall",
            "all_words",
        ]
        vals = {k: np.stack(r)[use, level] for k, r in records.items()}
        for k, v in vals.items():
            z = np.stack(audit[k])[use, level]
            detail.append(
                dict(
                    method=k,
                    level=tag,
                    n=len(v),
                    **dict(zip(metrics, v.mean(0), strict=True)),
                    missing=z[:, 3].sum(),
                    lost=(v[:, 3] == 0).sum(),
                    empty=estimates[k][use, level, 15].sum(),
                )
            )
            for ref in ["all_exact", "around_exact"]:
                if k == ref:
                    continue
                for m in ["subject_recall", "all_subjects", "word_recall", "all_words"]:
                    j = metrics.index(m)
                    delta, lo, hi = bootstrap(vals[ref][:, j] - v[:, j], np.arange(len(v)), n=3000)
                    diff.append(
                        dict(method=ref, baseline=k, level=tag, metric=m, delta=delta, lo=lo, hi=hi)
                    )
    write("witness_" + split + "_kept", detail)
    write("witness_" + split + "_paired", diff)
    clocks = []
    for k, data in timings.items():
        for j, tag in enumerate(["tiny", "short"]):
            use = np.array([bool(t[j]) for t in targets])
            a = np.stack(data)[:, j]
            clocks.append(
                dict(
                    method=k,
                    level=tag,
                    n=len(a),
                    eligible=use.sum(),
                    closure_words=a[use, 0].mean(),
                    fits=int(a[use, 1].sum()),
                    full=(a[:, 2] != 0).sum(),
                    max_visits=a[:, 2].max(),
                    seconds=a[:, 3].sum() / 1000,
                    median_ms=np.median(a[:, 3]),
                    p95_ms=np.quantile(a[:, 3], 0.95),
                )
            )
    write("witness_" + split + "_time", clocks)
    np.savez_compressed(HOME / f"witness_{split}.npz", **estimates)
    if split == "test":
        existing = json.loads((HOME / "accounts_texts.json").read_bytes())
        valid = [z for z, r in zip(source, targets, strict=True) if any(r)]
        assert len(valid) == len(existing["output"])
        existing["arms"] += list(choices)
        for t, v in zip(existing["output"], valid, strict=True):
            t += v
        (HOME / "witness_texts.json").write_text(json.dumps(existing))


if __name__ == "__main__":
    for split in sys.argv[1:]:
        run(split)
