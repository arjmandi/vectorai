"""Evaluate consistency signals by length and by matched source, with resampled uncertainty."""

import json
import sys
import time

import numpy as np

from .common import write
from .consistency_fit import CONFIG, data, predictions, target
from .longnovel_data import HOME


def metrics(y, positive):
    tp = np.count_nonzero(y & positive)
    tn = np.count_nonzero(~y & ~positive)
    fn = np.count_nonzero(y & ~positive)
    fp = np.count_nonzero(~y & positive)
    recall = tp / (tp + fn)
    spec = tn / (tn + fp)
    scale = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return dict(
        ba=0.5 * (recall + spec),
        mcc=(tp * tn - fp * fn) / scale if scale else 0.0,
        sensitivity=recall,
        specificity=spec,
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
    )


def paired(y, values, groups):
    matched = []
    for g in np.unique(groups):
        positive = values[(groups == g) & y]
        negative = values[(groups == g) & (~y)]
        if len(negative) and len(positive):
            d = positive[:, None] - negative[None, :]
            matched.append(np.mean((d > 0) + 0.5 * (d == 0)))
    if not matched:
        return 0, np.nan, np.nan, np.nan
    a = np.asarray(matched)
    rng = np.random.default_rng(349)
    z = a[rng.integers(len(a), size=(4000, len(a)))].mean(1)
    return len(a), a.mean(), *np.quantile(z, [0.025, 0.975])


def draws(labels, groups, positive, n=5000):
    # Generate a common set of exact-source weights across scales and methods.
    unique, idx = np.unique(groups, return_inverse=True)
    rand = np.random.default_rng(1507)
    weights = rand.multinomial(len(unique), np.full(len(unique), 1.0 / len(unique)), size=n).astype(
        float
    )
    names = list(positive)
    prediction = np.column_stack([positive[k] for k in names])

    def run(mask):
        result = 0.0
        for value in (True, False):
            keep = mask & (labels == value)
            count = np.bincount(idx[keep], minlength=len(unique))
            total = np.zeros((len(unique), len(names)))
            np.add.at(total, idx[keep], prediction[keep] == value)
            size = weights @ count
            result += 0.5 * ((weights @ total) / np.where(size > 0, size, np.nan)[:, None])
        return result

    return names, run


def evaluate(split):
    cfg = json.loads(CONFIG.read_bytes())
    d = data(split)
    y = target(split)
    shuffled = data(split, True)
    train = data("train")
    assert all(np.array_equal(d[k], shuffled[k]) for k in ("edition", "lang", "draft", "length"))
    t = time.perf_counter()
    score = predictions(d)
    elapsed = time.perf_counter() - t
    neg = predictions(shuffled)
    for tag in ("flow", "local", "full", "vote", "vote_plus", cfg["method"]):
        score[tag + "_wrong"] = neg[tag]
    positive = {}
    for tag, v in score.items():
        limit = np.take(
            cfg["threshold"][tag.removesuffix("_wrong")], (d["lang"] == "en").astype(int)
        )
        positive[tag] = v > limit
    root = "consistency_" + split
    rows = []
    diff = []
    audit = []
    choice = cfg["method"]
    group = d["edition"]
    sizes = d["length"]
    names, draw = draws(y, group, positive)
    replicas = []
    averages = []
    for length in np.unique(sizes):
        m = sizes == length
        bs = draw(m)
        replicas.append(bs)
        for label in ("all", "en", "zh"):
            keep = m if label == "all" else (m & (d["lang"] == label))
            audit.append(
                dict(
                    length=length,
                    lang=label,
                    n=keep.sum(),
                    error=y[keep].sum(),
                    editions=len(set(group[keep])),
                    seen=np.isin(group[keep], train["edition"]).sum(),
                    seen_drafts=np.isin(d["draft"][keep], train["draft"]).sum(),
                    constant=int(np.mean(y[keep]) in (0.0, 1.0)),
                )
            )
            if len(set(y[keep])) < 2:
                continue
            avg = []
            for j, tag in enumerate(names):
                value = metrics(y[keep], positive[tag][keep])
                k, p, a, b = paired(y[keep], score[tag][keep], group[keep])
                low, high = (
                    np.nanquantile(bs[:, j], [0.025, 0.975]) if label == "all" else (np.nan, np.nan)
                )
                rows.append(
                    dict(
                        method=tag,
                        chosen=int(tag == choice),
                        length=length,
                        lang=label,
                        n=keep.sum(),
                        **value,
                        lo=low,
                        hi=high,
                        pairs=k,
                        ordered=p,
                        p_lo=a,
                        p_hi=b,
                    )
                )
                avg.append(value["ba"])
            if label == "all":
                averages.append(np.asarray(avg))
    replicates = np.mean(replicas, 0)
    mean = np.mean(averages, 0)
    report = []
    for j, key in enumerate(names):
        a, b = np.nanquantile(replicates[:, j], [0.025, 0.975])
        subset = [z for z in rows if z["method"] == key and z["lang"] == "all"]
        k, rank, lwr, upr = paired(y, score[key], group)
        report.append(
            dict(
                method=key,
                chosen=int(key == choice),
                n=len(y),
                scales=len(subset),
                ba=mean[j],
                lo=a,
                hi=b,
                mcc=np.mean([v["mcc"] for v in subset]),
                pairs=k,
                ordered=rank,
                p_lo=lwr,
                p_hi=upr,
            )
        )
    for primary in sorted({"local", "flow", "vote", "full", choice}):
        k = names.index(primary)
        for j, key in enumerate(names):
            if k == j:
                continue
            q = np.nanquantile(replicates[:, k] - replicates[:, j], [0.025, 0.975])
            diff.append(dict(method=primary, baseline=key, ba=mean[k] - mean[j], lo=q[0], hi=q[1]))
    write(root + "_audit", audit)
    write(root + "_scales", rows)
    write(root + "_diff", diff)
    write(root, report)
    np.savez_compressed(HOME / (root + ".npz"), **score)
    print(split, "chosen", choice, "time to load all models and evaluate", elapsed, flush=True)
    for z in report:
        print(
            z["method"], *(round(z[k], 4) for k in ("ba", "lo", "hi", "mcc", "ordered")), flush=True
        )


if __name__ == "__main__":
    for split in sys.argv[1:]:
        evaluate(split)
