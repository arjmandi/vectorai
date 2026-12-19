"""Choose draft alignment and its strength on Multi-LexSum development items."""

import argparse
import json
import time
from dataclasses import dataclass
from itertools import product

import numpy as np

from src.accounts import WORDS
from src.data import OUT
from src.draft import normalize, rewards
from src.scope import Scope, cues

from .accounts_data import CAPS, HOME, LEVELS, books, refs
from .common import write
from .phrase_policy import aims, estimates, matches, settings

NAMES = ("zero", "overlap", "counts", "longest", "loose", "chain", "exact_run")
MODES = ("chain", "exact_run")
MIX = (0.125, 0.375, 0.667, 1.0)
GRAPH = aims(settings("graph"), "2")


def drafts(split, level, additional=False, partial=False):
    names = [f"hf_{level}_{split}.jsonl"]
    if additional and level == "tiny":
        names.append(f"hf_tiny_rest_{split}.jsonl")
    records = []
    for name in names:
        records.extend(map(json.loads, (HOME / name).read_text().splitlines()))
    d = {z["index"]: z for z in records}
    j = int(additional or level == "short")
    eligible = {i for i, t in enumerate(refs(split)) if t[j]}
    assert len(records) == len(d) and set(d) <= eligible
    if not partial and set(d) != eligible:
        raise ValueError(f"{level} has {len(d)} outputs for {len(eligible)} eligible records")
    return d


@dataclass
class Source:
    words: list
    terms: list
    closed: Scope
    open: Scope

    @classmethod
    def build(cls, doc):
        words = doc.body.split()
        mark = cues(words)
        return cls(
            words,
            normalize(doc.body),
            Scope.from_cues(mark, doc.words),
            Scope.from_cues(np.zeros(len(words), bool), doc.words),
        )

    def solve(self, feature, plan, level, earlier=(), closed=True):
        u, g = feature
        scope = self.closed if closed else self.open
        cfg = GRAPH[level]
        ids = scope.select(
            u, g, CAPS[level], cfg.runs, cfg.least, plan["scale"], 0.0, required=earlier
        )[0]
        if len(ids) > CAPS[level] or not set(earlier).issubset(ids):
            raise ArithmeticError("Invalid nested view")
        return ids


def basis(law, target, doc, j):
    if law == "zero":
        return None
    h = rewards(doc.terms, target, law)
    # Use one vote per matched word at the first scale. Give some credit for copresence.
    u = h[:, 1] if j == 0 else 0.5 * (h[:, 0] + h[:, 1])
    g = h[:-1, 2]
    return u, g


def combine(y, draft, j, plan):
    r = plan["mix"]
    if r == 0.0:
        return GRAPH[j].scores(y[:, j])
    u, g = draft
    factor = plan["bonus"]
    if r == 1.0:
        return u, factor * g
    b, e = GRAPH[j].scores(y[:, j])
    # Normalize with the *same* multiplicative factor on sites and adjacencies.
    # No expert target or reference length is used.
    denom = float(u.sum() + factor * g.sum())
    if not denom > 0:
        return b, e
    s = r * (b.sum() + e.sum()) / denom
    return (1.0 - r) * b + s * u, (1.0 - r) * e + s * factor * g


def grid(j):
    offset = (8.0, 12.0, 20.0, 32.0) if j == 0 else (48.0, 72.0, 120.0)
    gain = (0.0, 0.75) if j == 0 else (0.25, 0.9)
    for o in offset:
        yield dict(law="zero", mix=0.0, scale=o, bonus=0.0)
    for law in NAMES[1:]:
        for r, o, b in product(MIX, offset, gain if law != "counts" else (0.0,)):
            yield dict(law=law, mix=r, scale=o, bonus=b)


def dest(level, reader):
    return OUT / f"draft_{LEVELS[level]}_{reader}.json"


def fit(j, reader):
    start = time.perf_counter()
    all_docs = books("dev")
    targets = refs("dev")
    y = estimates("dev", "graph")
    model = drafts("dev", reader)
    trials = list(grid(j))
    print("fit", j, reader, len(trials), flush=True)
    stats = []
    for i, doc in enumerate(all_docs):
        if not targets[i][j]:
            continue
        data = Source.build(doc)
        terms = WORDS.findall(model[i]["text"].lower())
        seek = WORDS.findall(targets[i][j].lower())
        d = {k: basis(k, terms, data, j) for k in NAMES}
        row = []
        scores = {}
        cache = {}
        for rule in trials:
            key = rule["law"], rule["mix"], rule["bonus"]
            if key not in scores:
                scores[key] = combine(y[i], d[rule["law"]], j, rule)
            ids = data.solve(scores[key], rule, j)
            sig = tuple(ids)
            if sig not in cache:
                cache[sig] = matches(data.terms, ids, seek)
            row.append([cache[sig], len(ids), int(not len(ids))])
        stats.append(row)
        if len(stats) % 20 == 0:
            print("dev", len(stats), round(time.perf_counter() - start, 1), flush=True)
    means = np.mean(stats, 0)
    table = [
        dict(**plan, n=len(stats), rougeL=m[0], words=m[1], blank=m[2])
        for plan, m in zip(trials, means, strict=True)
    ]
    write(f"draft_{LEVELS[j]}_{reader}_grid", table)
    # Independent optimization per draft law, followed by a fixed nested application.
    groups = {law: [a for a in range(len(trials)) if trials[a]["law"] == law] for law in NAMES}
    groups["run"] = [a for a, t in enumerate(trials) if t["law"] in MODES]
    groups["only"] = [a for a in groups["run"] if trials[a]["mix"] == 1.0]
    groups["best"] = list(range(len(trials)))
    keep = {}
    for name, candidates in groups.items():
        p = max(candidates, key=lambda i: (means[i, 0], -means[i, 2], -means[i, 1], -i))
        keep[name] = trials[p]
        print(name, keep[name], means[p, 0], flush=True)
    dest(j, reader).write_text(json.dumps(keep, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pairs", nargs="+", choices=("tiny_tiny", "tiny_short", "short_short"))
    a = p.parse_args()
    for pair in a.pairs:
        target, reader = pair.split("_")
        fit(LEVELS.index(target), reader)
