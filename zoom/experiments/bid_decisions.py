"""Choose one display and a common forecast per feature bank on development books."""

import json
import time

import numpy as np
import pandas as pd

from src.data import OUT, RESULTS
from src.word_review import SCREENS, display

from .bid_data import Audit, Review
from .bid_fit import DESIGNS, Sensor
from .hop_data import titles

GRID = OUT / "bid-answers.json"


def roles():
    for channel in ("feedback", "bare", "observed"):
        for update in ["bayes"] if channel == "observed" else [channel, "bayes"]:
            yield channel, update


def score(j, net):
    reader = Review(j, net)
    checker = Audit(j, reader)
    out = []

    def add(mask, logits, method, channel, update):
        for screen in SCREENS:
            setup = dict(
                design=net.name, channel=channel, update=update, screen=screen, mode=method
            )
            show = display(logits, reader.words, screen)
            out.extend(checker.score(mask, show, setup, True))

    add(np.zeros(reader.fee.shape, bool), reader.prior, "none", "none", "none")
    for ch, rule in roles():
        p = reader.planner(ch)
        start = p.purchase(p.gain("change"), 4)
        for tag, w in (("quarter", start), ("all", np.ones_like(start))):
            add(w, reader.revise(w, ch, rule), tag, ch, rule)
    return out


def select(log):
    keys = ["design", "channel", "update", "screen"]
    ranked = log.groupby(keys + ["mode"], as_index=False)["reward"].mean()
    use = ranked.pivot(index=keys, columns="mode", values="reward").reset_index()
    use["mixed"] = 0.5 * (use["all"] + use.quarter)
    grid = {}
    for name in DESIGNS:
        part = use[use.design == name]
        grid[name] = {}
        for tag in ("none", "all", "mixed", "quarter"):
            chosen = part.sort_values(
                [tag, "channel", "update", "screen"], ascending=[False, True, True, True]
            ).iloc[0]
            grid[name][tag] = {k: chosen[k] for k in keys[1:]}
    return grid


if __name__ == "__main__":
    start = time.perf_counter()
    log = []
    for name in DESIGNS:
        net = Sensor(name)
        for j in titles("val"):
            log.extend(score(j, net))
            print(name, j, round(time.perf_counter() - start, 1), flush=True)
    data = pd.DataFrame(log)
    data.to_csv(RESULTS / "bid_decisions.csv", index=False)
    grid = select(data)
    print(grid, flush=True)
    GRID.write_text(json.dumps(grid, indent=2) + "\n")
