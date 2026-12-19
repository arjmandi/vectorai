"""Reproduce the trained title readout and verify all queue decisions on disclosure."""

import sys
import time

import numpy as np
import pandas as pd

from src.brush import Artist
from src.data import OUT, RESULTS
from src.forum_serve import ALL, FIXED, PEER, Checks, Rules, decide
from src.forum_zoom import observations

from .access_eval import load
from .brush_labels import DEST as DRAW
from .common import write
from .forum_bids import datasets, model
from .forum_cases import Grade, Input, blocks
from .forum_index import DEV, ORDER
from .peer_choose import chosen

RIDGE = OUT / "forum" / "title-linear.npz"


class Linear:
    def __init__(self, source, k):
        self.center, self.scale, self.beta, self.bias = [
            source[f"{f}_{k}"] for f in ("center", "scale", "coef", "bias")
        ]

    def predict(self, s):
        x = (observations(s) - self.center) / self.scale
        return x @ self.beta.T + self.bias


def train():
    data = datasets("full")
    t = time.perf_counter()
    labels = model(data)
    artifact = {}
    for k in (4, 8):
        scale, regressor = labels[k].direct.steps
        for key, z in zip(
            ("center", "scale", "coef", "bias"),
            (scale[1].mean_, scale[1].scale_, regressor[1].coef_, regressor[1].intercept_),
            strict=True,
        ):
            artifact[f"{key}_{k}"] = z
        compute = Linear(artifact, k)
        x = labels[k].samples.seen
        np.testing.assert_allclose(
            compute.predict(x), labels[k].predictions(x, ["ridge"])["ridge"], rtol=0.0, atol=1e-12
        )
    np.savez(RIDGE, **artifact)
    print("ridge", RIDGE.stat().st_size, round(time.perf_counter() - t, 3), flush=True)


def rules():
    base, plans = load()
    with np.load(RIDGE) as f:
        linear = {k: Linear(f, k) for k in (4, 8)}
    students = {k: Artist.load(k, DRAW / (k + ".npz")) for k in ("field", "integral")}
    return Rules(chosen(), linear, base, plans, students)


def eligible(name):
    return (*FIXED, *PEER) if name in DEV else ALL


def cpu(x, s, k, cfg):
    logits = {"title": x.title[s], "body": x.full[s]}
    bill = Checks(x.bcost[s], x.tcost[s], lambda v, m: logits[v][m])
    order = decide(x.ids[s], x.positions[s], bill, k, cfg)
    return bill, order


def reference():
    a = pd.read_csv(RESULTS / "forum_a_tasks.csv")
    v = pd.read_csv(RESULTS / "access_tasks.csv")
    s = pd.read_csv(RESULTS / "brush_tasks.csv")

    def lookup(name, k):
        if k in PEER:
            y = a[(a.method == k + "|8") & (a.task == name) & (a.subset == "all")]
        elif k in ("field", "integral"):
            y = s[(s.method == k) & (s.task == name)]
        else:
            if k in FIXED:
                method = k
                if name in DEV:
                    return (
                        a[(a.method == k) & (a.task == name) & (a.subset == "all")].iloc[0].ndcg10
                    )
            else:
                method = "single_prior_paid_10" if k == "first_10" else k + "|0.5"
            y = v[(v.method == method) & (v.task == name) & (v.subset == "all")]
        if len(y) != 1:
            raise ValueError((k, name, len(y)))
        return y.iloc[0].ndcg10

    return lookup


def audit(phase):
    cfg = rules()
    inspect = reference() if phase == "all" else None
    rows = []
    for name in ORDER if phase == "all" else ORDER[:1]:
        t = time.perf_counter()
        x = Input.read(name)
        g = Grade.read(x, release_test=True)
        for k in eligible(name) if phase == "all" else ALL:
            result = []
            total = work = 0
            for s in blocks(len(x.ids)):
                log, z = cpu(x, s, k, cfg)
                total += log.bill
                work += log.shown
                result.append(z)
            idx = np.vstack(result)
            np.testing.assert_array_equal(
                np.sort(idx, axis=1), np.broadcast_to(np.arange(32), idx.shape)
            )
            score = g.evaluate(idx[:, None, :])[:, 0, 0].mean()
            expected = inspect(name, k) if inspect is not None else score
            rows.append(
                dict(
                    task=name,
                    method=k,
                    n=len(idx),
                    calls=work,
                    tokens=total,
                    ndcg10=score,
                    reference=expected,
                    delta=score - expected,
                )
            )
            if abs(score - expected) > 1e-10:
                print("difference", rows[-1], flush=True)
        print(name, len(rows), round(time.perf_counter() - t, 2), flush=True)
        write("forum_counter_" + phase, rows)


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        train()
    elif sys.argv[1] in ("all", "pilot"):
        audit(sys.argv[1])
    else:
        raise ValueError(sys.argv[1])
