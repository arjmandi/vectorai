"""Paired source-only construction. No question enters state construction or packet fitting."""

import json
from collections import defaultdict

import numpy as np
from counter_inventory import SHA256
from counter_source import paired
from drop_data import align, inventory
from relation_blocks import combine
from relation_news import corpus
from surface_fit import ROOT, checked, parts, training

from common import save_json

TARGET = 512
LIMIT = 580
MANIFEST = ROOT / "counter-split.json"


def assign(pairs):
    groups = defaultdict(list)
    for a, b, info in pairs:
        assert a.group == b.group
        groups[a.group].append((a, b, info))
    blocks = sorted(groups.values(), key=lambda g: min(x.uid for x, _, _ in g))
    j = (len(blocks) + 4) // 5
    return dict(dev=blocks[:j], held=blocks[j:])


def cost(group):
    return sum(len(x.ids) + 2 for x, _, _ in group)


def packs(groups):
    # Longest first, stable input ties. Keep all members of each component together.
    if max(map(cost, groups)) > LIMIT + 2:
        raise ValueError("An overlap component is above the cap")
    total = sum(map(cost, groups))
    n = max(1, int(np.rint(total / (TARGET + 2))))
    order = sorted(groups, key=lambda g: -cost(g))
    while n <= len(groups):
        bins = [[] for _ in range(n)]
        size = [0] * n
        for g in order:
            k = size.index(min(size))
            bins[k].extend(g)
            size[k] += cost(g)
        if max(size) <= LIMIT + 2 and min(size) > 0:
            return bins
        n += 1
    raise ValueError("Failed to place all source groups")


def make(tok, block, i):
    before, after, info = zip(*block, strict=True)
    pair = [combine(tok, docs, i) for docs in (before, after)]
    u, v = pair
    assert u.text != v.text and len(u.ids) == len(v.ids) <= LIMIT
    np.testing.assert_array_equal(np.sort(u.ids), np.sort(v.ids))
    diff = np.flatnonzero(u.ids != v.ids)
    assert len(diff) == 2 * len(block)
    assert len(u.question_rows) == len(v.question_rows)
    aa, bb = [align(tok, x) for x in pair]
    refs = set()
    for a, b in zip(aa.question_rows, bb.question_rows, strict=True):
        assert a["qid"] == b["qid"] and a["question"] == b["question"]
        assert a["answers"] != b["answers"] and a["spans"] == b["spans"] and len(a["spans"]) == 1
        left, right = a["spans"][0]
        inside = diff[(diff >= left) & (diff < right)]
        if len(inside) != 1:
            raise ValueError("Target year did not change in exactly one piece")
        refs.add(int(inside[0]))
    return pair, dict(
        sources=[s.uid for s in before],
        groups=[s.group for s in before],
        alternate=v.uid,
        positions=diff.tolist(),
        targets=sorted(refs),
        gaps=[r["gap"] for r in info],
    )


def split(tok):
    pairs, counts = paired(tok)
    sets = assign(pairs)
    cohorts = {}
    spec = dict(source=SHA256, filters=counts, target=TARGET, bound=LIMIT)
    for scope, groups in sets.items():
        made = [make(tok, b, i) for i, b in enumerate(packs(groups))]
        seq, meta = zip(*made, strict=True)
        cohorts[scope] = list(seq)
        inv = inventory([a for a, _ in seq])
        for r, info in zip(inv["rows"], meta, strict=True):
            r.update(info)
        queries = [q for a, _ in seq for q in a.question_rows]
        inv["summary"].update(
            input_groups=len(groups),
            source_passages=sum(len(g) for g in groups),
            targets=sum(len(r["targets"]) for r in meta),
            changed=sum(len(r["positions"]) for r in meta),
            distinct_qid=len({q["qid"] for q in queries}),
            distinct_prompts=len({" ".join(q["question"].casefold().split()) for q in queries}),
        )
        spec[scope] = inv
    if MANIFEST.exists():
        if json.loads(MANIFEST.read_text()) != spec:
            raise ValueError("Date study inputs changed")
    else:
        save_json(MANIFEST, spec)
    return cohorts, spec


def overlap(tok, cohorts):
    train = set(parts(training(tok)))
    prior = set(parts(corpus(tok)))
    runs = {}
    out = {}
    for k, seq in cohorts.items():
        rows = []
        runs[k] = set()
        for i, pair in enumerate(seq):
            r = set()
            for doc in pair:
                r.update(parts(doc.ids))
            rows.append(
                dict(
                    i=i,
                    training=len(r & train),
                    attention=len(r & prior),
                    previous=len(r & runs[k]),
                )
            )
            runs[k].update(r)
        out[k] = dict(
            rows=rows,
            overlap_readout=sum(t["training"] > 0 for t in rows),
            overlap_attention=sum(t["attention"] > 0 for t in rows),
            overlap_within=sum(t["previous"] > 0 for t in rows),
        )
    out["common_between_splits"] = len(runs["dev"] & runs["held"])
    return out


if __name__ == "__main__":
    tok = checked()
    cohorts, spec = split(tok)
    for k in cohorts:
        print(k, spec[k]["summary"], flush=True)
    check = overlap(tok, cohorts)
    save_json(ROOT / "counter-overlap.json", check)
    print(check["common_between_splits"], flush=True)
