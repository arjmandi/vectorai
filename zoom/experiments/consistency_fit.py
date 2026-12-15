"""Train binary LongNovel review signals. Select cutoffs on the two validation files."""

import argparse
import json
import time

import numpy as np
from catboost import CatBoostClassifier, CatBoostRanker

from src.data import OUT

from .common import write
from .evidence_profile import FILES, HOME, output, records

CONFIG = OUT / "consistency.json"
FEATURES = dict(
    article=["source"],
    style=["style"],
    plain=["mass"],
    local=["local"],
    scan=["local", "scan"],
    flow=["local", "flow"],
    context=["local", "flow", "scan"],
    full=["local", "flow", "scan", "style", "source"],
)
SIMPLE = ("cover", "pair", "streak")
RULES = ("plain", "local", "flow", "scan", "context", "full")


def data(split, permute=False):
    packed = []
    for name in FILES:
        if not name.startswith(split + "_"):
            continue
        with np.load(output(name, permute), allow_pickle=False) as x:
            assert np.array_equal(x["case"], np.arange(len(x["case"])))
            q = dict(x)
        assert np.all((q["pairing"] != q["edition"]) == permute)
        q["length"] = np.full(len(q["case"]), int(name.split("_")[1].split("k")[0]))
        packed.append(q)
    return {k: np.concatenate([x[k] for x in packed]) for k in packed[0]}


def target(split):
    rows = []
    for name in FILES:
        if name.startswith(split + "_"):
            for z in records(name):
                raw = z["output"]
                d = json.loads(raw) if isinstance(raw, str) else raw
                s = int(d["score"])
                if not 0 <= s <= 5:
                    raise ValueError(f"{name} invalid grade")
                rows.append(s < 3)
    return np.array(rows, bool)


def features(raw, mode):
    return np.ascontiguousarray(
        np.column_stack([raw["lang"] == "en", *[raw[k] for k in FEATURES[mode]]]), "f"
    )


def fname(name):
    return HOME / ("reader-" + name + ".cbm")


def fit(threads):
    d = data("train")
    y = target("train")
    _, group = np.unique(d["edition"], return_inverse=True)
    order = np.argsort(group, kind="stable")
    rows = []
    for mode in FEATURES:
        x = features(d, mode)
        for paired in (False, True):
            if paired and mode not in ("style", "local", "flow", "scan", "full"):
                continue
            t = time.perf_counter()
            cfg = dict(
                iterations=210,
                depth=5,
                learning_rate=0.082,
                l2_leaf_reg=4.0,
                thread_count=threads,
                random_seed=173,
                allow_writing_files=False,
                verbose=False,
                border_count=64,
            )
            if paired:
                net = CatBoostRanker(loss_function="PairLogit", **cfg)
                net.fit(x[order], y[order].astype(int), group_id=group[order])
            else:
                net = CatBoostClassifier(loss_function="Logloss", **cfg)
                net.fit(x, y.astype(int))
            name = mode + ("_rank" if paired else "")
            path = fname(name)
            net.save_model(str(path))
            rows.append(
                dict(
                    method=name,
                    n=len(y),
                    features=x.shape[1],
                    seconds=time.perf_counter() - t,
                    bytes=path.stat().st_size,
                )
            )
            print(rows[-1], flush=True)
    write("consistency_train", rows)


def predictions(raw):
    est = {}
    for i, tag in zip((0, 2, 4), SIMPLE, strict=True):
        est[tag] = 1.0 - raw["mass"][:, i].astype(float)
    for mode in FEATURES:
        x = features(raw, mode)
        tag = mode + "_rank"
        net = CatBoostClassifier().load_model(str(fname(mode)))
        est[mode] = net.predict(x, prediction_type="RawFormulaVal", thread_count=1)
        if mode in ("style", "local", "flow", "scan", "full"):
            net = CatBoostRanker().load_model(str(fname(tag)))
            est[tag] = net.predict(x, thread_count=1)
            est[mode + "_vote"] = (est[mode] + est[tag]) * 0.5
    est["vote"] = np.mean([est[t + "_vote"] for t in ("flow", "local", "scan")], 0)
    est["vote_plus"] = 0.5 * est["vote"] + 0.5 * est["full_vote"]
    return est


def score(y, a):
    err = y.sum()
    good = (~y).sum()
    assert err and good
    return 0.5 * ((y & a).sum() / err + ((~y) & (~a)).sum() / good)


def evaluate(y, d, pred):
    return float(np.mean([score(y[d == k], pred[d == k]) for k in np.unique(d)]))


def select():
    raw = data("valid")
    y = target("valid")
    p = predictions(raw)
    masks = raw["lang"] == "en"
    rows = []
    cfg = {}
    for tag, v in p.items():
        cuts = np.unique(np.quantile(v, np.arange(10, 91, 2) / 100))
        cut = max(cuts, key=lambda a: (evaluate(y, raw["length"], v > a), -abs(a - np.median(v))))
        by = [
            max(cuts, key=lambda a: (evaluate(y[m], raw["length"][m], v[m] > a), -abs(a - cut)))
            for m in [~masks, masks]
        ]
        f = evaluate(y, raw["length"], v > cut)
        g = evaluate(y, raw["length"], v > np.take(by, masks.astype(int)))
        active = bool(g > f + 0.01)
        cfg[tag] = list(map(float, by if active else [cut, cut]))
        rows.append(
            dict(method=tag, shared=f, language=g, distinct=int(active), ba=g if active else f)
        )
    candidates = [
        r for r in rows if r["method"] not in ("article", "style", "style_rank", "style_vote")
    ]
    chosen = max(candidates, key=lambda r: r["ba"])["method"]
    cfg = dict(method=chosen, threshold=cfg)
    CONFIG.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    print(chosen, sorted(rows, key=lambda x: -x["ba"])[:5], flush=True)
    write("consistency_valid_choice", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("jobs", nargs="+", choices=("train", "select"))
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    for task in a.jobs:
        if task == "train":
            fit(a.threads)
        else:
            select()
