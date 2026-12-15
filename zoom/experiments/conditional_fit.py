"""Choose an imputation method, blend and display on the eight development titles."""

import json
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.special import expit, logit

from src.conditional import Imputer, Teacher, fuse
from src.conditional_tree import Ensemble
from src.data import OUT, RESULTS
from src.word_review import display

from .bid_data import Audit, Review
from .bid_fit import Sensor
from .common import write
from .fragment_fit import model, prediction, rows
from .hop_data import titles

CHOICE = OUT / "conditional-answers.json"
COST = time.perf_counter
TEACHER = "full_large"
DRAWS = ("mean", "median", "4", "16", "64")
SCREENS = ("1", "0.75", "1.25")


def ensemble():
    return Ensemble(CatBoostClassifier().load_model(str(model(TEACHER))))


class Inference:
    def __init__(self, tree, data, design):
        self.data = data
        self.teacher = Teacher(tree, design, data.fee.shape[1])
        self.models = {}

    def law(self, channel):
        if channel not in self.models:
            x = self.data
            mass, _ = x.signal(channel).expected(expit(x.prior))
            self.models[channel] = Imputer(mass, x.net.spec["medians"])
        return self.models[channel]

    def predict(self, mask, channel, kind, replies=None):
        data = self.data
        # The offline evaluator copies only purchased outputs. In deployment
        # the caller provides a redacted matrix from the actual batch of reads.
        if replies is None:
            replies = np.full(mask.shape, np.nan, "f")
            replies[mask] = data.reply[mask]
        return self.teacher.predict(self.law(channel), replies, mask, kind)

    def verify(self, j):
        mask = np.ones(self.data.fee.shape, bool)
        raw = np.load(prediction(TEACHER, j)).astype("d")
        x = self.predict(mask, "feedback", "mean")
        error = abs(raw - logit(x)).max()
        np.testing.assert_allclose(logit(x), raw, atol=2e-6, rtol=0.0)
        direct = display(raw, self.data.words, "1")
        new = display(logit(x), self.data.words, "1")
        return error, int(np.any(direct != new, axis=1).sum())


def variants():
    for channel in ("feedback", "observed"):
        for kind in DRAWS:
            for mode in ("paid", "all"):
                for weight in (0.5, 1.0):
                    yield channel, kind, mode, weight
    yield "feedback", "mean", "all", 0.0


def grid(net, tree, j):
    if j not in titles("val"):
        raise ValueError("Development only")
    results = []
    logs = []
    start = COST()
    data = Review(j, net)
    audit = Audit(j, data)
    design = rows(j, net.name)
    before = COST()
    teacher = Inference(tree, data, design)
    ready = COST()
    error, diff = teacher.verify(j)
    planner = data.planner("feedback")
    mask = planner.purchase(planner.gain("whole"), 4)
    other = data.revise(mask, "feedback", "feedback")
    last = None
    for channel, kind, mode, weight in variants():
        if last != (channel, kind):
            tick = COST()
            probs = teacher.predict(mask, channel, kind)
            took = COST() - tick
            last = channel, kind
            if weight:
                logs.append(
                    dict(
                        book=j,
                        n=len(mask),
                        channel=channel,
                        kind=kind,
                        design=before - start,
                        compile=ready - before,
                        replay=took,
                        parity=error,
                        changed=diff,
                    )
                )
        z = fuse(probs, other, mask, mode, weight)
        for screen in SCREENS:
            key = f"{channel}_{kind}_{mode}_{weight}_{screen}"
            opts = dict(
                method=key,
                channel=channel,
                draws=kind,
                mix=mode,
                weight=weight,
                screen=screen,
                samples=(int(kind) if kind.isdecimal() else 1) if weight else 0,
            )
            view = display(z, data.words, screen)
            results.extend(audit.score(mask, view, opts, grid=True))
    return results, logs


def run():
    net = Sensor("full")
    tree = ensemble()
    data = []
    timer = []
    start = COST()
    for j in titles("val"):
        entries, cost = grid(net, tree, j)
        data += entries
        timer += cost
        print(
            j,
            len(entries),
            round(COST() - start, 1),
            cost[0]["parity"],
            cost[0]["changed"],
            flush=True,
        )
    write("conditional_grid_books", data)
    write("conditional_grid_clock", timer)
    cols = ["method", "channel", "draws", "mix", "weight", "screen", "samples"]
    tab = (
        pd.DataFrame(data).groupby(cols, as_index=False)[["reward", "complete", "fraction"]].mean()
    )
    tab = tab.sort_values(["reward", "samples", "method"], ascending=[False, True, True])
    tab.to_csv(RESULTS / "conditional_grid.csv", index=False)

    def config(a):
        return a[["channel", "draws", "mix", "weight", "screen"]].iloc[0].to_dict()

    unblended = tab[(tab.weight == 1) & (tab["mix"] == "all")]
    selected = dict(
        best=config(tab), unblended=config(unblended), direct=config(tab[tab.weight == 0])
    )
    print(tab.head(10).to_string(index=False), selected)
    CHOICE.write_text(json.dumps(selected, indent=2) + "\n")


if __name__ == "__main__":
    run()
