"""Compare released generators to the same source-only extractors, paired by document."""

import argparse
import json
import re

import numpy as np

from .accounts_data import CAPS, HOME, LEVELS, inputs
from .accounts_eval import MEASURES
from .accounts_metrics import calc
from .common import write

NUM = re.compile("[0-9]+")
FIELDS = MEASURES + ["words", "over_cap", "unseen_digits", "has_unseen_digits", "distinct_digits"]
GENERATED = ("released", "clipped")


def loads(j, partial=False):
    lang = LEVELS[j]
    rows = list(map(json.loads, (HOME / f"hf_{lang}_test.jsonl").read_text().splitlines()))
    ids = {r["index"]: r for r in rows}
    assert len(rows) == len(ids)
    required = {i for i, (_, a) in enumerate(inputs()[0]["test"]) if a[j]}
    if not set(ids) <= required or (not partial and set(ids) != required):
        raise ValueError(f"{lang} has {len(ids)} results for {len(required)} references")
    return ids


def score(body, output, ref, cap):
    nums = set(NUM.findall(output))
    fresh = nums - set(NUM.findall(body))
    n = len(output.split())
    return [*calc(output, ref), n, n > cap, len(fresh), bool(fresh), len(nums)]


def collect(only=None):
    text = json.loads((HOME / "core_texts.json").read_bytes())
    original = inputs()[0]["test"]
    gen = [loads(i) if only is None or only == i else {} for i in range(2)]
    n = 0
    timing = []
    for j, z in enumerate(gen):
        if not z:
            continue
        a = list(z.values())
        secs = [v["seconds"] for v in a]
        timing.append(
            dict(
                model=LEVELS[j],
                n=len(a),
                seconds=sum(secs),
                setup=a[0]["setup"],
                threads=a[0]["threads"],
                median_s=np.median(secs),
                p95_s=np.quantile(secs, 0.95),
                at_input_limit=np.mean([v["in_tokens"] >= 1024 for v in a]),
                avg_output_tokens=np.mean([v["out_tokens"] for v in a]),
            )
        )
    arms = text["arms"] + list(GENERATED)
    result = []
    for i, (body, ref) in enumerate(original):
        if not any(ref):
            continue
        assert list(ref) == text["target"][n]
        output = text["output"][n]
        n += 1
        raw = [d.get(i, {}).get("text", "") for d in gen]
        output += [raw, [" ".join(x.split()[:k]) for x, k in zip(raw, CAPS, strict=True)]]
        assert len(output) == len(arms)
        row = []
        cache = {}
        for pair in output:
            item = []
            for j in range(2):
                key = pair[j], j
                if key not in cache:
                    cache[key] = (
                        score(body, pair[j], ref[j], CAPS[j])
                        if i in gen[j]
                        else [np.nan] * len(FIELDS)
                    )
                item.append(cache[key])
            row.append(item)
        result.append(row)
    assert n == len(text["output"])
    text["arms"] = arms
    if only is None:
        (HOME / "released_texts.json").write_text(json.dumps(text))
        write("released_time", timing)
    return arms, np.asarray(result, float)


def report(only=None):
    names, data = collect(only)
    val = np.isfinite(data[:, 0, :, 0])
    idx = [FIELDS.index(c) for c in ["rougeL", "stemL", "r2", "words", "has_unseen_digits"]]
    result = []
    pairs = []
    rng = np.random.default_rng(9071)
    for level in list(LEVELS) + ["paired", "all"] if only is None else [LEVELS[only]]:
        if level == "paired":
            x = data[val.all(1)].mean(2, keepdims=True)
        elif level == "all":
            x = data
        else:
            j = LEVELS.index(level)
            x = data[val[:, j], :, j : j + 1]
        assert len(x) > 1
        estimates = np.nanmean(x, axis=0).mean(1)
        n = len(x)
        for k, r in zip(names, estimates, strict=True):
            result.append(dict(method=k, level=level, n=n, **dict(zip(FIELDS, r, strict=True))))
            if k in ["predict3", "graph_strict", "rank", "lead", *GENERATED]:
                print(k, level, n, *(round(z, 5) for z in r[idx]), flush=True)
        choose = x[:, :, :, idx]
        weights = rng.multinomial(n, np.full(n, 1 / n), size=3000).astype("d")
        dims = choose.shape
        y = choose.reshape(n, -1)
        denom = weights @ np.isfinite(y).astype("d")
        assert np.min(denom) > 0
        dist = ((weights @ np.nan_to_num(y)) / denom).reshape(len(weights), *dims[1:]).mean(2)
        for k, target in enumerate(names):
            for baseline in GENERATED:
                if target == baseline:
                    continue
                ctrl = names.index(baseline)
                lo, hi = np.quantile(dist[:, k] - dist[:, ctrl], [0.025, 0.975], axis=0)
                for j, u in enumerate(idx):
                    pairs.append(
                        dict(
                            method=target,
                            baseline=baseline,
                            group=level,
                            metric=FIELDS[u],
                            delta=estimates[k, u] - estimates[ctrl, u],
                            lo=lo[j],
                            hi=hi[j],
                        )
                    )
    tag = "released" if only is None else "released_" + LEVELS[only]
    write(tag, result)
    write(tag + "_diff", pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--level", choices=LEVELS)
    a = p.parse_args()
    report(LEVELS.index(a.level) if a.level else None)
