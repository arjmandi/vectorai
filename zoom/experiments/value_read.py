"""Frozen choices for a response-generating answer reader. Predictions and targets stay separate."""

import argparse
import json

import numpy as np
import pandas as pd

from src.data import OUT
from src.offer import Menu, realized
from src.opportunity import fees, signal
from src.opportunity_net import Estimator, distribution

from .common import write
from .value_data import get

FOLDER = OUT / "value"
PICK = FOLDER / "selection.json"
SEEDS = (4694, 5190, 9175)
EPOCHS = (8, 20, 40)
BUDGETS = (64, 80, 96, 112, 128)
WEIGHTS = (0.0, 0.125, 0.25, 0.5, 1.0)


def models(name):
    ep, key = name.split("-")
    seeds = SEEDS if key == "avg" else [int(key)]
    return [Estimator.load(FOLDER / f"reader-{i}-{int(ep)}.npz") for i in seeds]


def crop(data, k):
    return {f: t[:, :k] if t.ndim >= 2 else t for f, t in data.items()}


def menu(a):
    priority = a["prior"] + 2 * a["head"][:, :, 2]
    return Menu.from_order(priority, fees(a["lengths"], a["question"]))


def names(d):
    return np.argsort(-(d["prior"] + 2 * d["head"][:, :, 2]), 1, kind="stable")


class Calls:
    def __init__(self, split):
        a, b, c = get(split)
        self.split = split
        self.a = a
        self.n = len(a["rows"])
        self.index = np.arange(self.n)
        self.cluster = c["cluster"]
        self.answers = c["grade"]
        self.gold = c["source"]
        self.late = (self.gold[:, 3:] > 0).any(1)
        self.hard = (np.take_along_axis(self.gold, names(a), axis=1)[:, 3:] > 0).any(1)
        self.raw = b
        self.x = signal(np.stack([a["starts"], a["ends"]], -1)[:, :, None], b)
        np.testing.assert_array_equal(b[:, :, :, 6], fees(a["lengths"], a["question"]))

    def outcome(self, which, buy):
        index = self.index[:, None] if which.ndim == 2 else self.index
        g = self.answers[index, which, buy]
        hit = self.gold[index, which]
        return np.stack((g[..., 0], g[..., 1], hit, g[..., 1] * hit), axis=-1)

    def payoffs(self, m, law, weight, force=False):
        k = law.prior.shape[1]
        j, w = realized(law, m.plan, self.x[:, :k], weight, force)
        return self.outcome(j, w)

    def trial(self, m, law, choice, weight, force=False):
        k = law.prior.shape[1]
        j, w = m.choose(law, choice, self.x[:, :k], weight, force)
        return self.outcome(j, w), j, w

    def baseline(self, depth=8):
        s = self.a["prior"] + 1.5 * (self.raw[:, :, 3, 2] - 0.5 * self.raw[:, :, 3, 3])
        j = s[:, :depth].argmax(1)
        return self.outcome(j, np.full(self.n, 4))


def calibration(law, calls):
    k = law.prior.shape[1]
    truth = calls.gold[:, :k]
    obs = calls.x[:, :k, None, :].transpose(0, 1, 3, 2)
    yes = np.take_along_axis(law.positive, obs, -1)[..., 0]
    no = np.take_along_axis(law.null, obs, -1)[..., 0]
    odds = np.where(truth[:, :, None] > 0, yes, no)
    positive = (-np.log(odds[truth == 1])).mean()
    negative = (-np.log(odds[truth == 0])).mean()
    addr = law.prior
    hit = truth.sum(1)
    true_prob = (addr * truth).sum(1) + (1 - hit) * (1.0 - addr.sum(1))
    response = calls.answers[:, :k, 0, 1]
    return dict(
        pre=(response[truth > 0] - law.cheap[truth > 0]).mean(),
        rmse=np.sqrt(((response[truth > 0] - law.cheap[truth > 0]) ** 2).mean()),
        identity=-np.log(true_prob.clip(min=1e-14)).mean(),
        positive=positive,
        negative=negative,
        average=0.5 * (positive + negative),
    )


def select():
    c = Calls("check")
    m = menu(c.a)
    rows = []
    for epoch in EPOCHS:
        for seed in (*SEEDS, "avg"):
            name = f"{epoch}-{seed}"
            d = distribution(models(name), c.a, 8).verify()
            stats = calibration(d, c)
            metric = []
            performance = {}
            for lab in ("none", "a0.2", "a0.3", "a0.2+a1.2", "a0.3+a1.3"):
                choice = np.full(c.n, m.labels.index(lab))
                outcome, j, w = c.trial(m, d, choice, 0.25)
                z = outcome.mean(0)
                metric.append(z)
                performance["f_" + lab] = z[1]
            em, f1, hit, grounded = np.mean(metric, axis=0)
            rows.append(
                dict(
                    name=name,
                    epoch=epoch,
                    individual=int(seed != "avg"),
                    em=em,
                    f1=f1,
                    hit=hit,
                    grounded=grounded,
                    score=f1 + 0.25 * hit - 0.002 * stats["average"],
                    **stats,
                    **performance,
                )
            )
    write("value_check_model", rows)
    a = pd.DataFrame(rows).sort_values(
        ["score", "individual", "epoch"], ascending=[False, False, True]
    )
    print(
        a[["name", "f1", "hit", "score", "average", "identity", "pre"]]
        .round(5)
        .to_string(index=False),
        flush=True,
    )
    x = dict(chosen=a.iloc[0]["name"], single=a[a.individual == 1].iloc[0]["name"])
    PICK.write_text(json.dumps(x, indent=2, sort_keys=True) + "\n")
    print(x, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["select"])
    p.parse_args()
    select()
