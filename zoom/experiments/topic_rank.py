"""Evaluate the inferred connection while holding sources, proposals and classifier size fixed."""

import sys
import time

import numpy as np
from catboost import CatBoostClassifier

from src.novel_hops import rank, standard, token_support

from .bridge_topics import arrays, root
from .common import write
from .hop_data import titles
from .hop_fit import fit, gather, target

ARMS = ("base", "feedback", "topic", "misplaced", "topic_only")
TYPES = ("lex", "dense", "mixed")


def pool(x, mode, limit):
    s = standard(x["tfidf"]) + standard(x["bm"]) + standard(x["characters"])
    if mode == "mixed":
        s = x["mixed"]
    elif mode == "dense":
        s = s + 2 * standard(x["dense"])
    return np.argsort(-s, axis=1, kind="stable")[:, :limit]


def feature_block(x, idx, short=False):
    a = standard(x)
    keep = [
        gather(x, idx),
        gather(x - x.max(1, keepdims=True), idx),
        gather(a, idx),
        gather(rank(x), idx),
    ]
    if not short:
        keep.extend(
            [
                np.broadcast_to(z, idx.shape)
                for z in (x.mean(1, keepdims=True), a.max(1, keepdims=True))
            ]
        )
    return np.stack(keep, axis=-1).astype("f")


def descriptors(d, x, idx, mode, token=None):
    names = ["bm", "stem", "tfidf", "summed", "count", "rare", "binary", "characters", "bigrams"]
    if mode in ("dense", "mixed"):
        names.extend(["dense", "raw"])
    if mode == "mixed":
        names.extend(["late", "mixed"])
    lengths = np.array([len(p.split()) for p in d["docs"]])
    qs = d["questions"]
    length = np.array([len(q.split()) for q in qs])
    conjunction = np.array([q.count(" and ") for q in qs])
    z = [
        np.stack(
            [
                lengths[idx],
                lengths[idx] / lengths.mean(),
                np.broadcast_to(length[:, None], idx.shape),
                np.broadcast_to(conjunction[:, None], idx.shape),
            ],
            axis=-1,
        ).astype("f")
    ]
    for name in names:
        z.append(feature_block(x[name], idx))
    if mode == "mixed":
        # Token ownership is over the proposal set. No source-to-source information here.
        ts = token_support(gather(token, idx))
        same = np.broadcast_to(np.arange(idx.shape[1]), idx.shape)
        z.extend(feature_block(v, same, short=True) for v in ts.values())
    return np.concatenate(z, axis=-1)


def design(j, mode, task, depth=64):
    d, x = arrays(j, task)
    home = root(task)
    idx = pool(x, mode, depth)
    a = None
    if mode == "mixed":
        with np.load(home / f"colbert-{j}.npz") as f:
            a = f["tokens"]
    base = descriptors(d, x, idx, mode, a)
    with np.load(home / f"topic-{mode}-{j}.npz") as f:
        v = gather(f["features"], idx).astype("f")
    if task == "hop" and j in titles("train"):
        y = gather(target(j, len(d["docs"])), idx)
    elif j in titles("train"):
        from .volume_features import target as labels

        y = labels(j, idx)
    else:
        y = None
    return idx, base, v, y


def frame(a, v, arm, j):
    if arm == "base":
        return a
    if arm == "feedback":
        return np.concatenate([a, v[:, :, 17:]], -1)
    if arm == "topic":
        return np.concatenate([a, v], -1)
    if arm == "topic_only":
        return np.concatenate([a[:, :, :4], v[:, :, :17]], -1)
    if arm == "misplaced":
        rng = np.random.default_rng(86436 + j)
        mixed = gather(v[:, :, :17], np.argsort(rng.random(v.shape[:2]), axis=1))
        return np.concatenate([a, mixed, v[:, :, 17:]], -1)
    raise ValueError(arm)


def model_path(task, mode, arm):
    return root(task) / f"connection-{mode}-{arm}.cbm"


def train(task, mode):
    t0 = time.perf_counter()
    examples = []
    for j in titles("train"):
        idx, a, v, y = design(j, mode, task)
        examples.append((a, v, y))
    info = []
    for arm in ARMS:
        features = []
        expected = []
        t = time.perf_counter()
        for j, (a, v, y) in enumerate(examples):
            keep = y >= 0
            features.append(frame(a, v, arm, j)[keep])
            expected.append(y[keep])
        x = np.concatenate(features)
        labels = np.concatenate(expected)
        del features
        model = fit(x, labels)
        model.save_model(str(model_path(task, mode, arm)))
        info.append(
            dict(
                mode=mode,
                arm=arm,
                n=len(x),
                positive=int(labels.sum()),
                features=x.shape[1],
                seconds=time.perf_counter() - t,
            )
        )
        print(
            "fit",
            mode,
            arm,
            len(labels),
            int(labels.sum()),
            round(time.perf_counter() - t0, 1),
            flush=True,
        )
        del x
    write(f"{task}_connection_{mode}_fit", info)


def score(task, mode):
    models = {
        arm: CatBoostClassifier().load_model(str(model_path(task, mode, arm))) for arm in ARMS
    }
    rows = []
    for j in titles("val") + titles("test"):
        start = time.perf_counter()
        idx, a, v, _ = design(j, mode, task)
        ready = time.perf_counter()
        answers = {}
        for arm, net in models.items():
            f = frame(a, v, arm, j)
            raw = net.predict(
                f.reshape(idx.size, -1), prediction_type="RawFormulaVal", thread_count=2
            )
            answers[arm] = raw.reshape(idx.shape)
        dest = root(task) / f"connection-{mode}-{j}.npz"
        np.savez(dest, ids=idx, **answers)
        rows.append(
            dict(
                mode=mode,
                book=j,
                n=len(idx),
                features=ready - start,
                models=time.perf_counter() - ready,
            )
        )
        print("score", mode, j, round(rows[-1]["features"], 2), flush=True)
    write(f"{task}_connection_{mode}_score", rows)


def results(j, task):
    from .hop_eval import order

    out = {}
    for mode in TYPES:
        with np.load(root(task) / f"connection-{mode}-{j}.npz") as a:
            for arm in ARMS:
                out[f"{mode}_{arm}"] = order(a[arm], a["ids"])
    return out


if __name__ == "__main__":
    task = sys.argv[1]
    assert task in ("hop", "volume")
    for mode in sys.argv[2:]:
        if mode in TYPES:
            train(task, mode)
            score(task, mode)
        elif mode in ("val", "test"):
            from .hop_eval import compare

            compare(
                task,
                mode,
                "connection",
                extra=lambda j: results(j, task),
                verify=("mixed_topic", "dense_topic", "lex_topic", "mixed_base"),
            )
        else:
            raise ValueError(mode)
