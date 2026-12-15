"""Whole-task and conditional sensitivity of conditional reranking and its opportunity cost."""

import sys

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.frontier import upper
from src.nano_order import NAMES

from .common import write
from .nano_data import DOMAINS
from .nano_purchase import ACTIONS, CAPS, cache

TARGET = "post_law4_8"
DRAWS = 5000


def table(f, task):
    keys = f["names"].tolist()
    q, z, p = f["width"], f["values"], f["tokens"]
    late = f["late"]
    main = q[:, keys.index(TARGET)]
    blind = q[:, keys.index("post_law0_8")]
    n = len(q)
    records = []
    for j, k in enumerate(keys):
        raw = z[:, j]
        d = dict(
            task=task,
            method=k,
            n=n,
            mean=q[:, j].mean(),
            tokens=p[:, j].mean(),
            zero=(raw[:, 0] == 0).mean(),
            late_n=late.sum(),
            late=raw[late, 0].mean() if late.any() else np.nan,
            changed=(q[:, j] != main).mean(),
            blind=(q[:, j] != blind).mean(),
            **dict(zip(NAMES, raw.mean(0), strict=True)),
        )
        for w in [0, 2, *ACTIONS]:
            d["at" + str(w)] = (q[:, j] == w).mean()
        records.append(d)
    return records


def realize(f):
    names = f["names"].tolist()
    aud = [k for k in names if "_fixed_" not in k]
    w = f["width"].astype("d")
    y = f["values"][:, :, 0]
    c = f["tokens"].astype("d")
    for rule in ("post", "raw"):
        for cap in CAPS:
            own = w[:, names.index(rule + "_law4_" + str(cap))].astype("i")
            probs = np.bincount(own, minlength=33) / len(own)
            ix = [names.index(f"{rule}_fixed_{j}") for j in range(33)]
            w = np.column_stack([w, w[:, ix] @ probs])
            y = np.column_stack([y, y[:, ix] @ probs])
            c = np.column_stack([c, c[:, ix] @ probs])
            names.append(rule + "_shuffle_" + str(cap))
    return names, aud, y, w, c


def envelope(keys, idx, y, w, c):
    out = {}
    for rule in ("post", "raw", "both"):
        fixed = np.array(
            [
                i
                for i, k in enumerate(keys)
                if "_fixed_" in k and (rule == "both" or k.startswith(rule + "_"))
            ]
        )
        for unit, charge in (("calls", w), ("tokens", c)):
            m = upper(charge[:, fixed], y[:, fixed], charge[:, idx])
            out[f"{rule}_{unit}"] = m.value
    return out


def evaluate(model):
    rng = np.random.default_rng(3492)
    records = []
    qgroups = None
    tasks = []
    individual = []
    permuted = []
    for key in DOMAINS:
        with np.load(cache(key, model)) as f:
            records.extend(table(f, key))
            names, targets, y, w, c = realize(f)
            idx = [names.index(k) for k in targets]
            m = len(y)
            opt = envelope(
                names,
                idx,
                y.mean(0, keepdims=True),
                w.mean(0, keepdims=True),
                c.mean(0, keepdims=True),
            )
            individual.append(opt["both_calls"][0])
            sample = rng.multinomial(m, np.full(m, 1.0 / m), size=DRAWS) / m
            j = names.index(TARGET)
            draw = np.argsort(rng.random((DRAWS, m)), axis=1)
            probs = f["posterior"][:, :, 0]
            actual = probs[np.arange(m), w[:, j].astype("i")]
            np.testing.assert_array_equal(actual, y[:, j])
            sim = probs[np.arange(m)[None], w[:, j].astype("i")[draw]].mean(1)
            permuted.append(sim)
            # Keep the trained decisions and their assigned budgets fixed in query resampling.
            result = [sample @ v for v in (y, w, c)]
            if qgroups is None:
                qgroups = [np.zeros_like(z) for z in result]
                labels = names
            assert names == labels
            for z, t in zip(qgroups, result, strict=True):
                z += t / len(DOMAINS)
            tasks.append([z.mean(0) for z in (y, w, c)])
    df = pd.DataFrame(records)
    macro = df.drop(columns="task").groupby("method", sort=False, as_index=False).mean()
    macro["task"] = "macro"
    macro["n"] = df.n.sum() // len(macro)
    macro["late_n"] = df.late_n.sum() // len(macro)
    pd.concat([macro, df], ignore_index=True).to_csv(
        RESULTS / f"nano_purchase_{model}.csv", index=False
    )

    y, w, c = np.asarray(tasks).transpose(1, 0, 2)
    n = len(y)
    weights = np.vstack(
        [
            np.ones(n) / n,
            rng.multinomial(n, np.ones(n) / n, size=DRAWS) / n,
            (np.ones((n, n)) - np.eye(n)) / (n - 1),
        ]
    )
    a, b, d = weights @ y, weights @ w, weights @ c
    best = envelope(labels, idx, a, b, d)
    best["task_calls"] = weights @ np.asarray(individual)
    qq = envelope(labels, idx, *qgroups)
    detail = []
    for j, k in enumerate(targets):
        if k.startswith(("steps_", "bins_")):
            cap = 8
            rule = "post"
        else:
            cap = int(k.rsplit("_", 1)[1])
            rule = k.split("_")[0]
        fixed = [
            rule + "_fixed_" + str(cap),
            rule + "_fixed_32",
            rule + "_law0_" + str(cap),
            rule + "_shuffle_" + str(cap),
            rule + "_tree4_" + str(cap),
            rule + "_ridge4_" + str(cap),
            rule + "_gap4_" + str(cap),
            rule + "_max4_" + str(cap),
            rule + "_oracle4_" + str(cap),
            TARGET,
        ]
        refs = {m: (v[:, j], qq[m][:, j] if m in qq else None) for m, v in best.items()}
        for name in dict.fromkeys(fixed):
            if name == k:
                continue
            pos = labels.index(name)
            refs[name] = (a[:, pos], qgroups[0][:, pos])
        score = a[:, idx[j]]
        for name, (ref, qr) in refs.items():
            samples = score - ref
            dif = samples[1 : DRAWS + 1]
            ordinary = np.percentile(dif, [2.5, 97.5])
            adjusted = np.percentile(dif, [2.5 / 3, 100.0 - 2.5 / 3])
            conditional = (
                np.percentile(qgroups[0][:, idx[j]] - qr, [2.5, 97.5])
                if qr is not None
                else (np.nan, np.nan)
            )
            primary = k == TARGET and name in ("both_calls", "post_law0_8", "post_shuffle_8")
            detail.append(
                dict(
                    method=k,
                    base=name,
                    primary=int(primary),
                    ndcg=score[0],
                    calls=b[0, idx[j]],
                    tokens=d[0, idx[j]],
                    ref=ref[0],
                    diff=samples[0],
                    lo=ordinary[0],
                    hi=ordinary[1],
                    adjusted_lo=adjusted[0],
                    adjusted_hi=adjusted[1],
                    query_lo=conditional[0],
                    query_hi=conditional[1],
                    drop_lo=samples[-n:].min(),
                    drop_hi=samples[-n:].max(),
                )
            )
    write("nano_purchase_" + model + "_diff", detail)
    rand = np.mean(permuted, axis=0)
    act = a[0, labels.index(TARGET)]
    write(
        "nano_purchase_" + model + "_permutation",
        [
            dict(
                method=TARGET,
                actual=act,
                expected=a[0, labels.index("post_shuffle_8")],
                observed=rand.mean(),
                low=np.percentile(rand, 2.5),
                high=np.percentile(rand, 97.5),
                p=(1 + np.sum(rand >= act)) / (DRAWS + 1),
            )
        ],
    )
    print(model, act, len(targets), flush=True)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        evaluate(key)
