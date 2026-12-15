"""Evaluate the price of one contiguous source interval in each summary."""

import json
import sys
import time

import numpy as np
import pandas as pd

from src.accounts import Account
from src.window_chain import direct, rewards, solve

from .accounts_data import CAPS, HOME, inputs
from .accounts_metrics import normalize
from .commitment import score
from .common import bootstrap, write


def measure(i, body, guide, ref):
    parsed = Account.parse(body)
    words = body.split()
    split = {0, *parsed.words.cumsum().tolist()}
    assert max(split) == len(words) and words == [w for p in parsed.pieces for w in p.split()]
    units = [normalize(word) for word in words]
    out = []
    for level in ("span", "sentence"):
        start = time.perf_counter()
        tables = [
            rewards(units, normalize(t), k, split if level == "sentence" else None)
            for t, k in zip(guide, CAPS, strict=True)
        ]
        prep = time.perf_counter() - start
        opts = {}
        for policy in ("joint", "independent", "forward", "backward"):
            start = time.perf_counter()
            plan = solve(tables) if policy == "joint" else direct(tables, policy)
            elapsed = time.perf_counter() - start
            assert plan.nested() or policy == "independent"
            (u, v), (s, t) = plan.intervals
            selected = [" ".join(words[a:b]) for a, b in plan.intervals]
            fits = [score(x, y) for x, y in zip(selected, guide, strict=True)]
            assert np.allclose(fits, plan.values)
            a, b = [score(x, y) for x, y in zip(selected, ref, strict=True)]
            end1 = u in split and v in split
            end2 = s in split and t in split
            assert level != "sentence" or end1 and end2
            opts[policy] = plan.mean()
            out.append(
                dict(
                    doc=i,
                    method=level + "_" + policy,
                    score=(a + b) / 2,
                    tiny=a,
                    short=b,
                    guide=plan.mean(),
                    words1=v - u,
                    words2=t - s,
                    blank1=int(u == v),
                    blank2=int(s == t),
                    inside1=int(u not in split),
                    inside2=int(s not in split),
                    cut1=int(v not in split),
                    cut2=int(t not in split),
                    both=int(end1 and end2),
                    nested=int(plan.nested()),
                    lost=v - u - max(0, min(t, v) - max(s, u)),
                    prep=prep,
                    seconds=elapsed,
                )
            )
        assert opts["joint"] + 1e-12 >= max(opts["forward"], opts["backward"])
        assert opts["joint"] <= opts["independent"] + 1e-12
    first = [" ".join(words[:k]) for k in CAPS]
    for name, pair in [("lead", first), ("guide", guide)]:
        a, b = [score(x, y) for x, y in zip(pair, ref, strict=True)]
        out.append(
            dict(
                doc=i,
                method=name,
                score=(a + b) / 2,
                tiny=a,
                short=b,
                words1=len(pair[0].split()),
                words2=len(pair[1].split()),
            )
        )
    return out


def run(label):
    if label == "draft":

        def load(tag):
            raw = (HOME / f"hf_{tag}_test.jsonl").read_text().splitlines()
            return {r["index"]: r["text"] for r in map(json.loads, raw)}

        tiny, short = load("tiny"), load("short")
        assert len(tiny) == 312 and len(short) == 616
    rows = []
    t0 = time.perf_counter()
    for i, (body, ref) in enumerate(inputs()[0]["test"]):
        if not all(ref):
            continue
        guide = ref if label == "expert" else [tiny[i], short[i]]
        rows.extend(measure(i, body, guide, ref))
        if (len(rows) // 10) % 32 == 0:
            print(label, len(rows) // 10, round(time.perf_counter() - t0, 1), flush=True)
    tag = "coherent_" + label
    frame = pd.DataFrame(rows)
    assert len(frame) == 312 * 10
    frame.to_csv(HOME / (tag + ".csv"), index=False)
    mean = frame.groupby("method").mean().drop(columns="doc")
    mean["n"] = 312
    mean.to_csv("results/" + tag + ".csv")
    print(mean[["score", "tiny", "short", "nested", "both"]].round(5), flush=True)
    diff = []
    for method in ("span_joint", "sentence_joint"):
        for control in mean.index:
            if control == method:
                continue
            for field in ("score", "tiny", "short", "nested"):
                a = frame.pivot(index="doc", columns="method", values=field)
                if a[control].isna().any():
                    continue
                x, y = a[method], a[control]
                est, lo, hi = bootstrap((x - y).to_numpy(), a.index.to_numpy())
                diff.append(
                    dict(
                        method=method,
                        control=control,
                        metric=field,
                        n=len(x),
                        score=x.mean(),
                        baseline=y.mean(),
                        diff=est,
                        lo=lo,
                        hi=hi,
                    )
                )
    write(tag + "_diff", diff)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("expert", "draft")
        run(job)
