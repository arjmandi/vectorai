"""Estimate the count and partner rates, always using document-held-out first estimates."""

from time import perf_counter

import numpy as np
from catboost import CatBoostClassifier

from src.checklist_multi import load_multi
from src.checklists import HOME, multirc
from src.partners import PartnerFeatures

from .common import write


def estimators():
    count = CatBoostClassifier().load_model(HOME / "partner-count.cbm")
    pair = CatBoostClassifier().load_model(HOME / "partner-rate.cbm")
    frequency = np.load(HOME / "partner-freq.npy")

    def get(x):
        c = count.predict_proba(x.count, thread_count=2)
        r = x.rates(lambda a: pair.predict_proba(a, thread_count=2)[:, 1])
        return c, r

    return get, frequency


def dataset(split):
    data = multirc(split)
    rows = [r for r, _ in data]
    if split == "train":
        with np.load(HOME / "partners-train.npz") as f:
            if not np.array_equal(f["inputs"], [r.fingerprint for r in rows]):
                raise ValueError("Cross-fit order changed")
            p = f["p"]
    else:
        with np.load(HOME / f"multirc-{split}-predictions.npz") as f:
            p = f["both"]
    offset = 0
    inputs, _ = load_multi(rows, split)
    for (r, key), neural in zip(data, inputs, strict=True):
        n, d = r.shape
        score = p[offset : offset + n * d].reshape(n, d)
        offset += n * d
        yield r, key, score, PartnerFeatures(r, score, neural)
    if offset != len(p):
        raise ValueError("Incorrect feature length")


def fit(tag, x, y, steps, seed, weight=None):
    net = CatBoostClassifier(
        loss_function="MultiClass" if tag == "count" else "CrossEntropy",
        iterations=steps,
        depth=5 if tag == "count" else 6,
        learning_rate=0.06,
        thread_count=2,
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
    )
    start = perf_counter()
    net.fit(x, y, sample_weight=weight)
    if tag == "count" and not np.array_equal(net.classes_, [2, 3, 4]):
        raise ValueError("Unexpected count labels")
    path = HOME / f"partner-{tag}.cbm"
    net.save_model(path)
    row = dict(
        tag=tag,
        pairs=len(x),
        dim=x.shape[1],
        bytes=path.stat().st_size,
        seconds=perf_counter() - start,
    )
    print(row, flush=True)
    return row


def train():
    counts, truth, examples = [], [], []
    for req, key, _, x in dataset("train"):
        counts.append(x.count)
        truth.append(key.marked(len(req.parts)).sum(0))
        examples.append(x.examples(key))
    y = np.minimum(np.concatenate(truth), 4).astype("i")
    freq = np.bincount(y)[2:].astype(float)
    np.save(HOME / "partner-freq.npy", freq / freq.sum())
    a = fit("count", np.vstack(counts), y, 230, 4181)
    pairs, label, weight = (np.concatenate(z) for z in zip(*examples, strict=True))
    del examples
    b = fit("rate", pairs, label, 420, 4182, weight / weight.mean())
    write("partners_fit", [a, b])


if __name__ == "__main__":
    train()
