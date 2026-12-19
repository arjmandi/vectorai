"""Choose the best of the previously specified word estimators on development only."""

import json
from dataclasses import asdict

import pandas as pd

from src.data import OUT, RESULTS

from .ladder_grid import ARMS, load_config
from .ladder_views import setup

CHOICE = OUT / "ladder-words.json"


def choose():
    y = []
    settings = {"common": asdict(setup())}
    for model in ARMS:
        settings[model] = asdict(load_config(model))
        for family in ("common", "tuned"):
            t = pd.read_csv(RESULTS / f"ladder_{family}_{model}.csv")
            assert len(t) == 5 and (t.n == 384).all()
            t["reader"] = family
            y.append(t)
    data = pd.concat(y, ignore_index=True)
    data["label"] = data.model + "-" + data.reader + "-" + data["mode"]
    data.to_csv(RESULTS / "ladder_validation.csv", index=False)
    strict = data[data["mode"] != "free"]
    direct = strict[~strict.model.isin(["pool", "flow", "scramble"])]
    groups = dict(
        strict=strict,
        free=data[data["mode"] == "free"],
        direct=direct,
        flow=strict[strict.model == "flow"],
        cheap=strict[strict.model.isin(["hard", "soft", "near", "shap"])],
        planned=strict[strict["mode"] == "plan"],
        common=strict[strict.reader == "common"],
    )
    cases = {name: frame.loc[frame.macro.idxmax(), "label"] for name, frame in groups.items()}
    for level in ("short", "medium", "long"):
        cases["by_" + level] = direct.loc[direct[level].idxmax(), "label"]
    print(
        data[data.label.isin(cases.values())][
            ["label", "macro", "short", "medium", "long"]
        ].to_string(index=False)
    )
    result = dict(choices=cases, settings=settings, candidates=len(data))
    CHOICE.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    choose()
