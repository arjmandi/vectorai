"""Calibrate observation models for word-limited explanations on training books."""

import json
import time

import numpy as np
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit, softmax

from src.data import OUT
from src.fragment_rank import marks

from .common import write
from .fragment_design import ROOT, cache
from .fragment_fit import prediction, rows
from .hop_data import titles
from .volume_data import BASE, gold

DESIGNS = ("start", "full")
SLOTS = 32
BINS = 10


def config(name):
    return OUT / f"bid-{name}.json"


def model(name, kind):
    return ROOT / f"sensor-{name}-{kind}.cbm"


def calibrated(x, y):
    # Monotone recalibration of an out-of-fold logit. Fractional base rates matter for value.
    def loss(a):
        z = x * a[0] + a[1]
        grad = expit(z) - y
        value = np.logaddexp(0.0, z).sum() - (z * y).sum()
        return value, np.array([(grad * x).sum(), grad.sum()])

    sol = minimize(loss, [1.0, 0.0], jac=True, method="L-BFGS-B", bounds=[(0.15, 3.0), (-4.0, 4.0)])
    if not sol.success:
        raise ArithmeticError(sol.message)
    return sol.x


def features(x, z):
    if z.shape[:2] != x.shape or x.shape[1] < SLOTS:
        raise ValueError("Check prior")
    local = x[:, :SLOTS]
    peak = -np.sort(-x, axis=1)[:, :10]
    base = np.stack([peak[:, 0], peak[:, 4], peak[:, 7], expit(x).sum(1)], axis=1)
    prior = np.broadcast_to(base[:, None, :], (*local.shape, 4))
    return np.concatenate([local[:, :, None], prior, z[:, :SLOTS]], axis=2, dtype="f")


def labeled(j, name):
    if j not in titles("train"):
        raise ValueError("Training titles only")
    with np.load(cache(j)) as f:
        ids = f["ids"]
    ix, hit, _ = marks(gold(j), ids)
    with np.load(BASE / f"ettin400-{j}.npz") as f:
        assert np.array_equal(ids[:, :SLOTS], f["ids"])
        reply = f["scores"][ix]
    z = np.load(prediction(name, j))[ix].astype("d")
    a = features(z, rows(j, name)[ix])
    return z, hit, reply, a


def fit(name):
    t0 = time.perf_counter()
    x, hit, answer, inputs = map(
        np.concatenate, zip(*[labeled(j, name) for j in titles("train")], strict=True)
    )
    slope, bias = calibrated(x, hit.astype("d"))
    target = hit[:, :SLOTS].ravel().astype("i")
    columns = inputs.reshape(len(target), -1)
    score = answer.ravel()
    sort = np.argsort(score, kind="stable")
    balance = 0.5 / np.bincount(target)[target]
    cdf = np.cumsum(balance[sort])
    edges = score[sort[np.searchsorted(cdf, np.arange(1, BINS) / BINS)]]
    bin_id = np.searchsorted(edges, score, side="right")
    medians = [float(np.median(score[bin_id == k])) for k in range(BINS)]
    par = dict(slope=slope, bias=bias, edges=edges.tolist(), medians=medians)
    load = time.perf_counter() - t0
    results = []

    def train(kind, x, y, iters=160, depth=5):
        t = time.perf_counter()
        cb = CatBoostClassifier(
            iterations=iters,
            depth=depth,
            learning_rate=0.087,
            l2_leaf_reg=6.0,
            random_seed=48211,
            border_count=96,
            thread_count=2,
            verbose=False,
            allow_writing_files=False,
        )
        cb.fit(x, y)
        cb.save_model(str(model(name, kind)))
        info = dict(
            method=name,
            kind=kind,
            n=len(y),
            positive=int(target.sum()),
            columns=x.shape[1],
            prepare=load if kind == "feedback" else 0.0,
            train=time.perf_counter() - t,
            bytes=model(name, kind).stat().st_size,
        )
        results.append(info)
        print(info, flush=True)

    train("feedback", np.column_stack([columns, score]), target, 220, 6)
    train("bare", np.column_stack([columns[:, :5], score]), target, 120, 4)
    for k, value in enumerate(["negative", "positive"]):
        use = target == k
        train(value, columns[use], bin_id[use], 120 if not k else 75, 4)
        counts = np.bincount(bin_id[use], minlength=BINS).astype(float) + 1.0
        par[value] = (counts / counts.sum()).tolist()
    config(name).write_text(json.dumps(par, indent=2) + "\n")
    return results


def raw(cb, x):
    return cb.predict(x, prediction_type="RawFormulaVal", thread_count=1)


class Sensor:
    def __init__(self, name):
        if name not in DESIGNS:
            raise ValueError("Unknown observation source")
        self.name = name
        self.spec = json.loads(config(name).read_text())
        self.base = CatBoostClassifier().load_model(str(ROOT / f"tree-{name}--1.cbm"))
        self.models = {
            k: CatBoostClassifier().load_model(str(model(name, k)))
            for k in ("feedback", "bare", "negative", "positive")
        }

    def prior(self, z):
        x = raw(self.base, z.reshape(-1, z.shape[-1])).reshape(z.shape[:2])
        return x.astype("f").astype("d")

    def adjust(self, x):
        return np.clip(x * self.spec["slope"] + self.spec["bias"], -22, 16)

    def update(self, feat, reply, mask, kind="feedback"):
        if (
            kind not in ["feedback", "bare"]
            or reply.shape != mask.shape
            or mask.shape != feat.shape[:2]
            or mask.dtype != bool
            or not np.isfinite(reply[mask]).all()
        ):
            raise ValueError("Only access the purchased signal")
        if not mask.any():
            return np.empty(0)
        x = feat[mask]
        if kind == "bare":
            x = x[:, :5]
        return raw(self.models[kind], np.column_stack([x, reply[mask]]).astype("f"))

    def channels(self, feat, kind="feedback"):
        q, n, d = feat.shape
        a = feat.reshape(-1, d)

        def conditional(key):
            cb = self.models[key]
            v = np.zeros((len(a), BINS))
            v[:, cb.classes_.astype(int)] = cb.predict_proba(a, thread_count=1)
            return 0.98 * v.reshape(q, n, BINS) + 0.02 * np.array(self.spec[key])

        neg = conditional("negative")
        if kind == "observed":
            pos = conditional("positive")
        elif kind in ("feedback", "bare"):
            z = np.empty_like(neg)
            for i, b in enumerate(self.spec["medians"]):
                v = a[:, :5] if kind == "bare" else a
                z[:, :, i] = raw(
                    self.models[kind], np.column_stack([v, np.full(len(a), b, "f")])
                ).reshape(q, n)
            pos = softmax(np.log(neg) + z, axis=2)
        else:
            raise ValueError("Unknown likelihood")
        return neg, pos

    def bins(self, reply):
        return np.searchsorted(self.spec["edges"], reply, side="right")


if __name__ == "__main__":
    log = []
    for name in DESIGNS:
        log.extend(fit(name))
        write("bid_fit", log)
