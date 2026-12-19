"""Estimate a joint source-count prior and discrete conditional review channels.

Fit only on the training titles. The reviewed score is the released 400M model
on the same first-stage proposals used in hop_combined. The 32M model is absent.
"""

import json
import sys
import time

import numpy as np
from catboost import CatBoostClassifier
from scipy.special import softmax

from src.data import OUT
from src.reread import Forecast

from .bridge_topics import root
from .common import write
from .hop_combined import NETS, data, path, predict
from .hop_data import titles
from .hop_eval import records
from .hop_policy import marked

BINS = 8
NET = NETS[-1]
H = 4
CHANNELS = ("local", "separate", "pooled")
PROFILES = ("predicted", "common", "independent")


def table_path(task):
    return OUT / f"{task}_reread.json"


def model_file(task, section):
    return str(root(task) / f"reread-{section}.cbm")


def summary(x):
    # All features were created before receiving any cross-encoder signal.
    return np.concatenate([x.mean(1), x.std(1), x[:, 0]], axis=1)


def marked_count(task, j, d):
    assert j in titles("train")
    x, y = records(j, task)
    marks = marked(x, y, d["ids"], j)
    t = marks["needed"]
    h = np.bitwise_count(np.bitwise_or.reduce(marks["hits"], axis=1)).astype(int)
    return t * (H + 1) + h, marks["aligned"]


def fit(task):
    ds, counts, risk = [], [], []
    for j in titles("train"):
        sample = data(j, task, (NET,))
        y, mask = marked_count(task, j, sample)
        counts.append(y[mask])
        ds.append({k: a[mask] for k, a in sample.items()})
    x, y, score = (np.concatenate([d[k] for d in ds]) for k in ("x", "y", NET))
    labels = np.concatenate(counts)
    if not np.isin(y, [0, 1]).all() or labels.max() >= (H + 1) ** 2:
        raise ValueError("Check alignment and support multiplicity")
    # Balanced class quantiles let rare large responses get their own bins.
    z = score.ravel()
    target = y.ravel()
    sort = np.argsort(z)
    weight = 0.5 / np.bincount(target)[target]
    cdf = np.cumsum(weight[sort])
    edges = z[sort[np.searchsorted(cdf, np.arange(1, BINS) / BINS)]]
    bin_id = np.searchsorted(edges, z, side="right")
    medians = [float(np.median(z[bin_id == i])) for i in range(BINS)]
    hist = np.bincount(labels, minlength=(H + 1) ** 2)
    settings = dict(
        edges=edges.tolist(),
        scores=medians,
        distribution=(hist / hist.sum()).tolist(),
        train_titles=titles("train"),
        positives=int(y.sum()),
        aligned=len(x),
        bins=BINS,
    )

    def train(name, a, b, iterations, depth):
        start = time.perf_counter()
        model = CatBoostClassifier(
            loss_function="MultiClass",
            learning_rate=0.11,
            depth=depth,
            iterations=iterations,
            l2_leaf_reg=6,
            thread_count=2,
            verbose=False,
            random_seed=4961,
            allow_writing_files=False,
            border_count=64,
        ).fit(a, b)
        model.save_model(model_file(task, name))
        elapsed = time.perf_counter() - start
        risk.append(
            dict(method=name, n=len(a), d=a.shape[1], labels=len(np.unique(b)), seconds=elapsed)
        )
        print(task, name, len(a), a.shape[1], round(elapsed, 2), flush=True)

    train("count", summary(x), labels, 80, 4)
    for g, label in enumerate(["negative", "positive"]):
        idx = target == g
        train(label, x.reshape(len(z), -1)[idx], bin_id[idx], 120 if not g else 80, 4)
        counts = np.bincount(bin_id[idx], minlength=BINS).astype(float) + 1.0
        settings[label] = (counts / counts.sum()).tolist()
    write(task + "_reread_fit", risk)
    table_path(task).write_text(json.dumps(settings, indent=2) + "\n")


def prob(model, a, width):
    result = np.zeros((len(a), width))
    result[:, model.classes_.astype(int)] = model.predict_proba(a, thread_count=2)
    return result


class Prior:
    def __init__(self, task):
        self.spec = json.loads(table_path(task).read_text())
        self.base = CatBoostClassifier().load_model(path(task, "bare"))
        self.local = CatBoostClassifier().load_model(path(task, "large_local"))
        self.conditional = {
            label: CatBoostClassifier().load_model(model_file(task, label))
            for label in ["count", "negative", "positive"]
        }

    def encode(self, x):
        q, n, d = x.shape
        inp = x.reshape(-1, d)
        laws = {}
        w = np.exp(np.clip(predict(self.base, x), -15.0, 15.0))
        common = np.broadcast_to(self.spec["distribution"], (q, (H + 1) ** 2))
        pi = 0.95 * prob(self.conditional["count"], summary(x), common.shape[1]) + 0.05 * common
        # A product prior, truncated to 1..H marks and conditioned to be inside.
        e = np.zeros((q, H + 1))
        e[:, 0] = 1
        for odds in w.T:
            e[:, 1:] += odds[:, None] * e[:, :-1]
        independent = np.zeros((q, H + 1, H + 1))
        t = np.arange(1, H + 1)
        independent[:, t, t] = e[:, 1:] / e[:, 1:].sum(1, keepdims=True)
        for label in ["negative", "positive"]:
            shared = np.broadcast_to(self.spec[label], (q, n, BINS))
            pred = prob(self.conditional[label], inp, BINS).reshape(q, n, BINS)
            laws[label] = 0.98 * pred + 0.02 * shared
        # Set the likelihood ratio proportional to the ordinary learner's
        # predicted odds at each bin center. Enforce normalization for each site.
        aug = np.empty((q, n, d + 1), "f")
        aug[:, :, :d] = x
        logit = np.empty((q, n, BINS))
        for i, s in enumerate(self.spec["scores"]):
            aug[:, :, -1] = s
            logit[:, :, i] = predict(self.local, aug)
        sep = laws["positive"]
        p = laws["negative"]
        model = softmax(logit + np.log(p), axis=-1)
        return {
            "odds": w,
            "predicted": pi.reshape(q, H + 1, H + 1),
            "common": common.reshape(q, H + 1, H + 1),
            "independent": independent,
            "negative": p,
            "local": model,
            "separate": sep,
            "pooled_negative": np.broadcast_to(self.spec["negative"], p.shape),
            "pooled": np.broadcast_to(self.spec["positive"], p.shape),
        }

    def observed(self, values):
        return np.searchsorted(self.spec["edges"], values, side="right").astype(int)

    def revise(self, x, values, base, mask):
        assert np.isfinite(values[mask]).all()
        scores = base.copy()
        if np.any(mask):
            columns = np.column_stack([x[mask], values[mask]])
            scores[mask] = self.local.predict(
                columns, prediction_type="RawFormulaVal", thread_count=2
            )
        return scores


def forecast(pred, channel, profile):
    null = "pooled_negative" if channel == "pooled" else "negative"
    return Forecast(pred["odds"], pred[null], pred[channel], pred[profile])


if __name__ == "__main__":
    fit(sys.argv[1])
