"""Coverage, abstention and quality with local implications on original word addresses."""

import json
import sys
import time
from collections import defaultdict

import numpy as np

from src.scope import CAUTION, Scope, cues

from .accounts_data import HOME, books, refs
from .accounts_eval import summarize
from .common import write
from .phrase_eval import CAUTION as ORIGINAL
from .phrase_eval import outcome
from .phrase_inputs import P
from .phrase_policy import aims, estimates, settings


def rules(doc):
    terms = doc.body.split()
    c = cues(terms)
    ext = cues(terms, True)
    options = {
        "all": Scope.from_cues(c, doc.words),
        "near": Scope.from_cues(c, doc.words, 3),
        "extended": Scope.from_cues(ext, doc.words),
        "around": Scope.from_cues(ext, doc.words, shoulders=2),
        "sentence": Scope.from_cues(np.ones(len(c), bool), doc.words),
    }
    return c, ext, options


def audit(mark, visible, sid):
    touched = np.bincount(sid, weights=visible, minlength=int(sid[-1]) + 1) > 0
    present = int((mark & visible).sum())
    skipped = mark & ~visible & touched[sid]
    return [
        int(mark.sum()),
        int((mark & touched[sid]).sum()),
        present,
        int(skipped.sum()),
        float(skipped.any()),
        float(bool(present)),
    ]


def run(split):
    assert CAUTION == ORIGINAL
    before = time.perf_counter()
    docs = books(split)
    targets = refs(split)
    base = json.loads((P / f"addresses-{split}.json").read_bytes())
    direct = estimates(split, "direct")
    graph = estimates(split, "graph")
    cfg = settings("graph")
    programs = {k: aims(cfg, k) for k in ("1", "2", "3")}
    assert cfg["primary"] == "2"
    assert programs["2"][1].runs == 6
    outputs = []
    results = defaultdict(list)
    warnings = defaultdict(list)
    traces = defaultdict(list)
    for i, doc in enumerate(docs):
        mark, ext, opt = rules(doc)
        result = {
            k: base[i][k]
            for k in ["graph_strict", "direct_same", "graph_runs1", "graph_runs3", "graph_free"]
        }
        for group, states in [("graph", graph[i]), ("direct", direct[i])]:
            for typ, scope in opt.items():
                for run in ["1", "2", "3"] if typ == "all" else ["2"]:
                    k = group + "_" + typ + run
                    path = scope.read(states, programs[run])
                    result[k] = [p[0] for p in path]
                    traces[k].append([[p[1], p[2], p[3], p[4], p[5]] for p in path])
        sid = np.repeat(np.arange(len(doc.words)), doc.words)
        sums, notes, rendered = outcome(doc, result, targets[i])
        outputs.append(result)
        for k, r in sums.items():
            results[k].append(r)
            checks = []
            for j, ids in enumerate(result[k]):
                use = np.zeros(len(mark), bool)
                use[ids] = True
                data = notes[k][j].tolist() + audit(mark, use, sid) + audit(ext, use, sid)
                if k.split("_")[1][:-1] in ("all", "extended", "around", "sentence"):
                    assert data[3] == 0
                if k.split("_")[1][:-1] in ("extended", "around", "sentence"):
                    assert data[8 + 6 + 4] == 0
                checks.append(data)
            warnings[k].append(checks)
        if i % 100 == 0:
            print(split, i, len(docs), round(time.perf_counter() - before, 1), flush=True)
    (HOME / f"scope-{split}.json").write_text(json.dumps(outputs))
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
    labels += [
        group + "_" + k
        for group in ["primary", "wide"]
        for k in ["total", "touched", "present", "omitted", "skipped", "any"]
    ]
    report = []
    for k, data in warnings.items():
        z = np.stack(data)
        for j, level in enumerate(["tiny", "short"]):
            select = np.isfinite(z[:, j, 1])
            v = z[select, j]
            record = dict(
                method=k, level=level, n=len(v), **dict(zip(labels, v.mean(0), strict=True))
            )
            if k in traces:
                metrics = np.stack(traces[k])[select, j]
                record.update(
                    credit=metrics[:, 0].mean(),
                    probes=metrics[:, 1].mean(),
                    states=metrics[:, 2].mean(),
                    closed=metrics[:, 3].mean(),
                    residual=metrics[:, 4].max(),
                )
            else:
                record.update(
                    {m: np.nan for m in ["credit", "probes", "states", "closed", "residual"]}
                )
            report.append(record)
    write(f"scope_{split}_audit", report)
    measurements = {k: np.stack(x) for k, x in results.items()}
    for name in ["accounts", "phrase"]:
        with np.load(HOME / f"{name}_{split}.npz") as f:
            for k in ["lead", "rank", "joint", "lock", "direct_strict", "graph_word"]:
                if k in f:
                    measurements[k] = f[k]
    summarize(
        measurements,
        f"scope_{split}",
        ["graph_all2", "graph_all3", "graph_around2", "direct_all2"],
        list(measurements),
    )
    np.savez_compressed(HOME / f"scope_{split}.npz", **measurements)


if __name__ == "__main__":
    for split in sys.argv[1:]:
        run(split)
