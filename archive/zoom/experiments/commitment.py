"""Separate intrinsic source retention cost from the error of a document-only writer."""

import json
import sys
import time

import numpy as np
import pandas as pd
from rapidfuzz.distance import LCSseq

from src.accounts import WORDS
from src.two_alignments import balanced, overlap

from .accounts_data import CAPS, HOME, inputs
from .accounts_metrics import normalize, rouge
from .common import bootstrap, write

BUDGETS = (CAPS, (8, 24), (12, 36), (24, 72), (32, 64), (48, 64), (48, 96), (48, 192), (48, 288))
MODES = ("word", "strict", "token")


def units(text, mode):
    if mode == "token":
        return normalize(text)
    w = text.split()
    if mode == "strict":
        return tuple(w)
    if mode != "word":
        raise ValueError(mode)
    return tuple(tuple(WORDS.findall(z.lower())) or (z,) for z in w)


def from_source(body, positions):
    q = body.split()
    return " ".join(q[i] for i in positions)


def score(a, b):
    return rouge(normalize(a), normalize(b))


def runs(ids):
    return len(ids) - sum(b == a + 1 for a, b in zip(ids, ids[1:], strict=False))


def evaluate(i, body, guide, ref, mode, deploy):
    s = units(body, mode)
    t, r = refs = [units(x, mode) for x in guide]
    truth = [units(x, mode) for x in ref]
    start = time.perf_counter()
    profile = balanced(s, refs)
    duration = time.perf_counter() - start
    shared = max(len(p.common) for p in profile.pairs)
    x, y, z = [LCSseq.similarity(p, q) for p, q in [(s, t), (s, r), (t, r)]]
    assert x == max(len(p.first) for p in profile.pairs)
    assert y == max(len(p.second) for p in profile.pairs)
    independent = profile.separate(x, y)
    assert independent.pinned <= shared <= min(x, y, z)
    status = dict(
        doc=i,
        unit=mode,
        source=len(s),
        tiny=len(t),
        short=len(r),
        tiny_source=x / max(1, len(t)),
        short_source=y / max(1, len(r)),
        tiny_short=z / max(1, len(t)),
        triple=shared / max(1, len(t)),
        same_at_maxima=independent.pinned / max(1, len(t)),
        insertions=len(t) - z,
        union=len(t) + len(r) - z,
        joint_cost=x + y - independent.pinned,
        entire_in_short=int(z == len(t)),
        entire_in_source=int(x == len(t)),
        entire_short_in_source=int(y == len(r)),
        all_three=int(shared == len(t)),
        common=shared,
        front=len(profile.pairs),
        max_front=profile.largest,
        nodes=profile.visits,
        trace=profile.traces,
        seconds=duration,
    )
    out = []
    for c, d in BUDGETS:
        plans = {
            "optimal": profile.ceiling(c, d),
            "separate": profile.separate(c, d),
            "append": profile.append(s, refs, c, d),
        }
        for name, p in plans.items():
            f, g = p.first, p.second
            assert np.isclose(p.score1, overlap(s, t, f)) and np.isclose(p.score2, overlap(s, r, g))
            assert len(f) <= c and len(g) <= d and (name == "separate" or p.nested)
            assert plans["optimal"].score <= plans["separate"].score + 1e-12
            assert plans["optimal"].score >= plans["append"].score - 1e-12
            a, b = overlap(s, truth[0], f), overlap(s, truth[1], g)
            if mode != "token":
                f0 = score(from_source(body, f), ref[0])
                g0 = score(from_source(body, g), ref[1])
            else:
                f0, g0 = a, b
            loss = len(set(f) - set(g))
            out.append(
                dict(
                    doc=i,
                    unit=mode,
                    first=c,
                    second=d,
                    policy=name,
                    guide=p.score,
                    mean=(a + b) / 2,
                    tiny=a,
                    short=b,
                    ordinary_tiny=f0,
                    ordinary_short=g0,
                    ordinary=(f0 + g0) / 2,
                    words1=len(f),
                    words2=len(g),
                    runs1=runs(f),
                    runs2=runs(g),
                    nested=int(p.nested),
                    lost=loss,
                    retained=1 - loss / max(1, len(f)),
                    credited=p.pinned,
                )
            )
        if deploy and (c, d) == CAPS:
            for name, h in [
                ("generated", guide),
                ("clipped", [" ".join(a.split()[:k]) for a, k in zip(guide, CAPS, strict=True)]),
            ]:
                a, b = [rouge(units(x, mode), y) for x, y in zip(h, truth, strict=True)]
                f0, g0 = [score(x, y) for x, y in zip(h, ref, strict=True)]
                aa, bb = [units(x, mode) for x in h]
                cost = len(aa) - LCSseq.similarity(aa, bb)
                out.append(
                    dict(
                        doc=i,
                        unit=mode,
                        first=c,
                        second=d,
                        policy=name,
                        guide=np.nan,
                        mean=(a + b) / 2,
                        tiny=a,
                        short=b,
                        ordinary_tiny=f0,
                        ordinary_short=g0,
                        ordinary=(f0 + g0) / 2,
                        words1=len(aa),
                        words2=len(bb),
                        runs1=np.nan,
                        runs2=np.nan,
                        nested=int(cost == 0),
                        lost=cost,
                        retained=1 - cost / max(1, len(aa)),
                        credited=np.nan,
                    )
                )
    return status, out


def report(label, data, info):
    base = "commitment_" + label
    sm = pd.DataFrame(info)
    stats = []
    for mode, d in sm.groupby("unit"):
        stats.append(
            dict(
                unit=mode,
                n=len(d),
                **d.drop(columns=["doc", "unit"]).mean().to_dict(),
                elapsed=d.seconds.sum(),
                max_time=d.seconds.max(),
                max_size=d.max_front.max(),
                entire_count=int(d.all_three.sum()),
                max_trace=d.trace.max(),
            )
        )
    write(base + "_source", stats)
    sm.to_csv(HOME / (base + "_runs.csv"), index=False)
    df = pd.DataFrame(data)
    df.to_csv(HOME / (base + "_scores.csv"), index=False)
    summary = df.groupby(["unit", "first", "second", "policy"])
    final = summary.mean().drop(columns="doc")
    final["n"] = summary.size()
    final.reset_index().to_csv("results/" + base + ".csv", index=False)
    rows = []
    for (mode, c, d), group in df.groupby(["unit", "first", "second"]):
        matrix = group.set_index(["policy", "doc"])
        a = matrix.loc["optimal"].sort_index()
        for key in group.policy.unique():
            if key == "optimal":
                continue
            b = matrix.loc[key].sort_index()
            assert np.array_equal(a.index, b.index)
            for what in [
                "mean",
                "ordinary",
                "tiny",
                "short",
                "ordinary_tiny",
                "ordinary_short",
                "retained",
            ]:
                y = (a[what] - b[what]).to_numpy()
                v, lw, up = bootstrap(y, a.index.to_numpy(), n=3000)
                rows.append(
                    dict(
                        unit=mode,
                        first=c,
                        second=d,
                        method="optimal",
                        control=key,
                        measure=what,
                        n=len(y),
                        score=a[what].mean(),
                        baseline=b[what].mean(),
                        difference=v,
                        lo=lw,
                        hi=up,
                        win=int((y > 1e-12).sum()),
                        loss=int((y < -1e-12).sum()),
                    )
                )
    write(base + "_diff", rows)


def run(label):
    deploy = label == "draft"
    if deploy:

        def read(level):
            raw = (HOME / f"hf_{level}_test.jsonl").read_text().splitlines()
            return {r["index"]: r["text"] for r in map(json.loads, raw)}

        guide1, guide2 = read("tiny"), read("short")
        assert len(guide1) == 312 and len(guide2) == 616
    rows, info = [], []
    examples = inputs()[0]["test"]
    for mode in ("word",) if deploy else MODES:
        start = time.perf_counter()
        count = 0
        for i, (body, ref) in enumerate(examples):
            if not all(ref):
                continue
            guide = (guide1[i], guide2[i]) if deploy else ref
            a, b = evaluate(i, body, guide, ref, mode, deploy)
            rows.extend(b)
            info.append(a)
            count += 1
            if count % 32 == 0 or count == 312:
                print(
                    label,
                    mode,
                    count,
                    round(time.perf_counter() - start, 1),
                    a["front"],
                    flush=True,
                )
        assert count == 312
    report(label, rows, info)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("expert", "draft")
        run(job)
