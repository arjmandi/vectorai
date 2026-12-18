"""Only the first queue is eligible for training. Never open a purchased response."""

import sys

import numpy as np

from src import mango, nectarine
from src.data import squad
from src.guten import check
from src.pansy import STAGES, path, reopen, tag
from src.pansy_fit import NAMES, folds, learn
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import score, write


def labeled(x, stage):
    data = squad(stage)
    items = mango.reopen(stage)["item"]
    right = data.labels[items] == x["ids"]
    truth = []
    for span in x["location"]:
        y = [
            score(data.docs[int(i)][a:b], data.refs[j])[1]
            for i, (a, b), j in zip(x["ids"], span, items, strict=True)
        ]
        truth.append(y)
    return np.array(truth), right, data.cluster[items]


def read(stage):
    x = reopen(stage, "input")
    raw = nectarine.reopen(stage)
    check(np.array_equal(x["chosen"], raw["chosen"]))
    j = nectarine.SIGNALS.index(("exact", 3))
    x["disagreement"] = raw["disagree"][:, j]
    return x


def run(stage, action):
    check(stage in STAGES and action in ("export", "verify"))
    base = "PANSY-" + stage.upper() + "-PREDICTION"
    check_seals(
        "PANSY-PLAN",
        "PANSY-FIT-PLAN",
        "PANSY-CORE",
        "PANSY-INPUT-CODE",
        "PANSY-CALIBRATION",
        "PANSY-FIT-CODE",
        "MANGO-CORE",
        "PANSY-TUNE-INPUT",
        "NECTARINE-CORE",
    )
    if action == "verify":
        check_seals(base)
    fitting = read("tune")
    dest = fitting if stage == "tune" else read(stage)
    y, right, group = labeled(fitting, "tune")
    f = folds(group)
    pred = []
    records = []
    for j, key in enumerate(mango.MODES):
        p, details = learn(fitting, dest, (y[j], right), f, stage, j)
        pred.append(p)
        records.extend(dict(stage=stage, mode=key, **item) for item in details)
        print(stage, key, len(details), tag(p), flush=True)
    file = path(stage, "prediction")
    check(action == "export" or file.exists())
    sha = save(file, dict(names=np.array(NAMES), pred=np.stack(pred)))
    rows = []
    for j, mode in enumerate(mango.MODES):
        for i, k in enumerate(NAMES):
            t = pred[j][i]
            rows.append(
                dict(
                    stage=stage,
                    mode=mode,
                    model=k,
                    n=len(t),
                    mean=float(t.mean()),
                    minimum=float(t.min()),
                    maximum=float(t.max()),
                    calibration=tag(y[j], right, f),
                    output=tag(t),
                    sha=sha,
                )
            )
    for k, data in (("prediction", rows), ("fits", records)):
        name = f"pansy_{stage}_{k}"
        if action == "export":
            write(name, data)
        check(table(name) == [{k: str(v) for k, v in row.items()} for row in data])
    print("verified", stage, action, len(records), sha, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
