"""Choose the full-list correction by held-out novel, independently for each contract."""

import argparse
import json

import numpy as np
import pandas as pd

from src.data import OUT
from src.reading_budget import log_wait

from .common import write
from .hop_data import titles
from .race_calibrate import ARMS, EPOCHS, pred
from .race_panel import READERS, Panel, display, reference, summarize

CHOICE = OUT / "race-corrections.json"
MODES = ("single", "nested")
METHODS = ("plain", *ARMS)
DIRECT = ("plain", "local", "solo", "ordered", "combined")


def predictions(d, policy):
    value = d.prior.astype("d")
    if policy["arm"] != "plain":
        change = np.load(pred(policy["arm"], policy["epoch"], d.j))
        value = value + policy["blend"] * change.astype("d")
    return value - policy["price"] * log_wait(d.cost, 1024.0)


def select():
    values = []
    for j in titles("val"):
        d = Panel(j)
        for arm in METHODS:
            for ep in (0,) if arm == "plain" else EPOCHS:
                for blend in (0.0,) if arm == "plain" else (0.5, 1.0):
                    for price in (0.5, 1.0, 1.5):
                        config = dict(arm=arm, epoch=ep, blend=blend, price=price)
                        v = predictions(d, config)
                        for mode in MODES:
                            values.append(dict(**config, **d.development(v, mode)))
        print(j, len(values), flush=True)
    a = pd.DataFrame(values)
    keys = ["mode", "arm", "epoch", "blend", "price"]
    averages = a.groupby(keys, as_index=False).agg(
        {k: "mean" for k in ("complete", "fraction", "reward", "words")}
    )
    write("race_correction_validation", averages.to_dict("records"))
    locked = {}
    for mode in MODES:
        trial = averages[averages["mode"] == mode].sort_values(
            ["reward", "complete", "words", "epoch", "arm"],
            ascending=[False, False, True, True, True],
        )

        def pick(arms, trial=trial):
            return trial[trial.arm.isin(arms)][keys[1:]].to_dict("records")[0]

        locked[mode] = {name: pick([name]) for name in METHODS}
        locked[mode].update(
            direct=pick(DIRECT), selected=pick(METHODS), survival=pick(["joint", "integral"])
        )
        print(trial.drop_duplicates("arm").round(5).to_string(index=False), flush=True)
    CHOICE.write_text(json.dumps(locked, sort_keys=True, indent=2) + "\n")


def contrasts(mode, group, cap):
    for method in ["selected", "survival", "direct", "joint"]:
        if method not in ("selected", "survival") and (cap != 0 or group != "primary"):
            continue
        for other in ("direct", *READERS, *METHODS):
            if (group != "primary" or cap != 0) and other not in ("full", "full_blend", "direct"):
                continue
            yield method, other


def main(part):
    config = json.loads(CHOICE.read_text())
    values = []
    for j in titles(part):
        d = Panel(j)
        for mode, methods in config.items():
            for name, policy in methods.items():
                scores = predictions(d, policy)
                show = display(scores, d.cost, mode)
                values.extend(d.grade(show, mode, name))
    frame = summarize(values, "race_correction_" + part, contrasts, [reference(part)])
    print(
        frame[(frame["subset"] == "primary") & (frame.cap == 0) & (frame["mode"].isin(MODES))]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("part", choices=["select", "val", "test"])
    a = arg.parse_args()
    if a.part == "select":
        select()
    else:
        main(a.part)
