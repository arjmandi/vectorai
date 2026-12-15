"""Fit and evaluate summary detectors with two retrieved windows per claim."""

import json
import sys
import time

import numpy as np
from catboost import CatBoostClassifier

from src.data import OUT
from src.review import aggregate

from .common import write
from .consistency_eval import draws, metrics, paired
from .consistency_fit import CONFIG, data, evaluate, predictions, target
from .nli_setup import HOME

POLICY = OUT / "nli_policy.json"
BOTH = ["evidence", "relation", "retrieve"]
FEATURES = dict(
    first=["first"],
    nli=["evidence"],
    retrieval=["retrieve"],
    local=BOTH,
    scan=[*BOTH, "nscan"],
    flow=[*BOTH, "nflow"],
    combined=[*BOTH, "local"],
    full=[*BOTH, "local", "nscan", "nflow", "style", "source"],
)
RAW = ("mean", "minimum", "oppose", "strong", "one_mean", "one_oppose", "contrast", "conflict")
CANDIDATES = ("nli", "local", "scan", "flow", "combined", "full", "vote")
BASE = ("local", "scan", "full", "style", "flow", "vote_plus")


def arrays(split):
    with np.load(HOME / (split + "-inputs.npz")) as d:
        items = d["items"]
        cost = np.diff(d["ptr"])
        meta = d["meta"]
    logits = np.load(HOME / (split + "-logits.npy"))
    assert len(logits) == len(meta) == len(cost) == items[-1]
    assert (items % 2 == 0).all() and (np.diff(items) > 0).all()
    return items, cost, meta, logits


def frames(split):
    addr = HOME / ("pooled-" + split + ".npz")
    if not addr.is_file():
        pos, size, meta, scores = arrays(split)
        t = time.perf_counter()
        entries = [aggregate(meta[i:j], scores[i:j]) for i, j in zip(pos, pos[1:], strict=False)]
        elapsed = time.perf_counter() - t
        np.savez(addr, **{k: np.stack([e[k] for e in entries]) for k in entries[0]})
        write(
            "nli_" + split + "_pool",
            [
                dict(
                    split=split,
                    n=len(entries),
                    pairs=len(meta),
                    tokens=int(size.sum()),
                    seconds=elapsed,
                )
            ],
        )
    raw = data(split.removesuffix("_wrong"), split.endswith("_wrong"))
    with np.load(addr) as x:
        assert len(raw["edition"]) == len(x["first"])
        raw.update({"n_" + k: x[k] for k in x})
    return raw


def inputs(z, name):
    return np.ascontiguousarray(
        np.column_stack(
            [z["lang"] == "en", *[z["n_" + k] if "n_" + k in z else z[k] for k in FEATURES[name]]]
        ),
        "f",
    )


def checkpoint(tag):
    return str(HOME / ("detector-" + tag + ".cbm"))


def fit():
    train = frames("train")
    y = target("train")
    rows = []
    for name in FEATURES:
        x = inputs(train, name)
        t = time.perf_counter()
        model = CatBoostClassifier(
            iterations=210,
            depth=5,
            learning_rate=0.082,
            l2_leaf_reg=4.0,
            thread_count=2,
            random_seed=173,
            allow_writing_files=False,
            verbose=False,
            border_count=64,
        )
        model.fit(x, y.astype(int))
        model.save_model(checkpoint(name))
        row = dict(method=name, n=len(y), features=x.shape[1], seconds=time.perf_counter() - t)
        print(row, flush=True)
        rows.append(row)
    write("nli_learner", rows)


def predict(z):
    p = {}
    for i, name in enumerate(RAW):
        p[name] = z["n_raw"][:, i]
    for name in FEATURES:
        model = CatBoostClassifier().load_model(checkpoint(name))
        p[name] = model.predict(inputs(z, name), prediction_type="RawFormulaVal", thread_count=1)
    p["vote"] = np.mean([p[k] for k in ("local", "scan", "flow", "combined", "full")], 0)
    return p


def select():
    raw = frames("valid")
    y = target("valid")
    lang = raw["lang"] == "en"
    d = raw["length"]
    scores = predict(raw)
    cfg, table = {}, []
    for name, a in scores.items():
        cuts = np.unique(np.quantile(a, np.arange(10, 91, 2) / 100))
        shared = max(cuts, key=lambda x: (evaluate(y, d, a > x), -abs(x - np.median(a))))
        by = [
            max(cuts, key=lambda x: (evaluate(y[m], d[m], a[m] > x), -abs(x - shared)))
            for m in [~lang, lang]
        ]
        single = evaluate(y, d, a > shared)
        separate = evaluate(y, d, a > np.take(by, lang.astype(int)))
        use = bool(separate > single + 0.01)
        cfg[name] = list(map(float, by if use else [shared, shared]))
        table.append(
            dict(
                method=name,
                shared=single,
                language=separate,
                distinct=int(use),
                ba=separate if use else single,
            )
        )
    choice = max((u for u in table if u["method"] in CANDIDATES), key=lambda r: r["ba"])["method"]
    raw_rule = max((u for u in table if u["method"] in RAW), key=lambda r: r["ba"])["method"]
    policy = dict(method=choice, simple=raw_rule, cut=cfg)
    POLICY.write_text(json.dumps(policy, indent=2, sort_keys=True) + "\n")
    print("Selected", choice, raw_rule, flush=True)
    write("nli_choice", table)


def report(split, base, choice, d, y, score, positive, compare):
    """Match the earlier grouped resampling. Use the same draws across all controls."""
    group = d["edition"]
    sizes = d["length"]
    names, draw = draws(y, group, positive)
    replicas, averages, rows, results, diff = [], [], [], [], []
    for length in np.unique(sizes):
        m = sizes == length
        bs = draw(m)
        replicas.append(bs)
        for label in ("all", "en", "zh"):
            keep = m if label == "all" else (m & (d["lang"] == label))
            if len(set(y[keep])) < 2:
                continue
            avg = []
            for j, tag in enumerate(names):
                r = metrics(y[keep], positive[tag][keep])
                k, f, lo, hi = paired(y[keep], score[tag][keep], group[keep])
                left, right = (
                    np.nanquantile(bs[:, j], [0.025, 0.975]) if label == "all" else (np.nan, np.nan)
                )
                rows.append(
                    dict(
                        method=tag,
                        chosen=int(tag == choice),
                        length=length,
                        lang=label,
                        n=int(keep.sum()),
                        **r,
                        lo=left,
                        hi=right,
                        pairs=k,
                        ordered=f,
                        p_lo=lo,
                        p_hi=hi,
                    )
                )
                avg.append(r["ba"])
            if label == "all":
                averages.append(np.asarray(avg))
    replicates = np.mean(replicas, 0)
    mean = np.mean(averages, 0)
    for j, key in enumerate(names):
        a, b = np.nanquantile(replicates[:, j], [0.025, 0.975])
        sel = [z for z in rows if z["method"] == key and z["lang"] == "all"]
        k, f, lo, hi = paired(y, score[key], group)
        results.append(
            dict(
                method=key,
                chosen=int(key == choice),
                n=len(y),
                scales=len(sel),
                ba=mean[j],
                lo=a,
                hi=b,
                mcc=np.mean([v["mcc"] for v in sel]),
                pairs=k,
                ordered=f,
                p_lo=lo,
                p_hi=hi,
            )
        )
    for primary in sorted(set(compare)):
        k = names.index(primary)
        for j, key in enumerate(names):
            if k != j:
                a, b = np.nanquantile(replicates[:, k] - replicates[:, j], [0.025, 0.975])
                diff.append(dict(method=primary, baseline=key, ba=mean[k] - mean[j], lo=a, hi=b))
    root = base + "_" + split
    write(root + "_scales", rows)
    write(root + "_diff", diff)
    write(root, results)
    np.savez_compressed(HOME / (root + ".npz"), **score)
    print(split, choice, flush=True)
    for z in results:
        print(
            z["method"], *(round(z[k], 4) for k in ("ba", "lo", "hi", "mcc", "ordered")), flush=True
        )


def controls(d):
    old = predictions(d)
    frozen = json.loads(CONFIG.read_bytes())
    language = (d["lang"] == "en").astype(int)
    names = sorted(set((*BASE, frozen["method"])))
    score = {"old_" + k: old[k] for k in names}
    flags = {"old_" + k: old[k] > np.take(frozen["threshold"][k], language) for k in names}
    return score, flags


def assess(split):
    rule = json.loads(POLICY.read_bytes())
    choice = rule["method"]
    study = frames(split)
    y = target(split)
    wrong = frames(split + "_wrong")
    assert all(np.array_equal(study[k], wrong[k]) for k in ("edition", "lang", "draft", "length"))
    score = predict(study)
    language = (study["lang"] == "en").astype(int)
    for k, v in predict(wrong).items():
        if k in CANDIDATES or k in (rule["simple"], "first", "retrieval"):
            score[k + "_wrong"] = v
    flags = {
        k: v > np.take(rule["cut"][k.removesuffix("_wrong")], language) for k, v in score.items()
    }
    old, past = controls(study)
    score.update(old)
    flags.update(past)
    report(
        split,
        "nli",
        choice,
        study,
        y,
        score,
        flags,
        (choice, "flow", "local", "full", rule["simple"]),
    )


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "fit":
            fit()
        elif job == "select":
            select()
        elif job == "pool":
            frames("valid")
        elif job in ("valid", "test"):
            assess(job)
        else:
            raise ValueError(job)
