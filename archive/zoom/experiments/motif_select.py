"""Choose on validation novels, including the opportunity to retain the original model."""

import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from src.motif_rank import GOALS, SCOPES

from .common import write
from .motif_data import SAVE, location
from .motif_rank import scores
from .pivot_eval import counts, get_book
from .volume_data import titles

PLAN = SAVE / "choice.json"
SIMPLE = ("common_mass", "common_log", "related_mass", "related_log")
WIDTHS = (1, 3, 5, 8, 16, 32, 64, 128, 512)


@dataclass(frozen=True)
class Recipe:
    mode: str
    goal: str = "each"
    coefficient: float = 1.0

    @property
    def name(self):
        return f"{self.mode}-{self.goal}-{self.coefficient:g}"

    def compute(self, values):
        if self.mode == "prior":
            return values["prior"]
        if self.mode in SIMPLE:
            cur = values[self.mode]
        else:
            minds = GOALS if self.goal == "ensemble" else [self.goal]
            cur = np.mean([values[self.mode + "_" + g] for g in minds], axis=0, dtype="d")
        return (1 - self.coefficient) * values["prior"] + self.coefficient * cur


def recipes():
    yield Recipe("prior")
    for mode in SIMPLE:
        yield Recipe(mode)
    for mode in SCOPES:
        for goal in (*GOALS, "ensemble"):
            for c in (0.25, 0.5, 0.75, 1.0):
                yield Recipe(mode, goal, c)


def grade(meta, x):
    idx = np.argsort(-x, axis=1, kind="stable")
    values = counts(idx, meta["hit"], meta["cost"], meta["needed"], WIDTHS)
    record = {}
    for key, sub in (("primary", "all"), ("hop4", "four")):
        mask = meta["groups"][key]
        for cap in (8, 32):
            k = WIDTHS.index(cap)
            for metric, label in (("complete", ""), ("fraction", "part_")):
                record[f"{label}{sub}_{cap}"] = values[metric][mask, k].mean()
        record["early_" + sub] = values["fraction"][mask, :4].mean()
    return record


def select():
    raw = []
    menu = {r.name: r for r in recipes()}
    for j in titles("val"):
        with np.load(location(j)) as v, np.load(scores(j)) as t:
            meta = get_book(j, v["ids"])
            data = dict(t)
        for key, r in menu.items():
            raw.append(dict(book=j, method=key, **grade(meta, r.compute(data))))
    write("motif_development_books", raw)
    x = pd.DataFrame(raw).groupby("method").mean().drop(columns="book")
    ref = x.loc[Recipe("prior").name]
    x["eligible"] = (x.all_8 >= ref.all_8 - 0.01) & (x.all_32 >= ref.all_32 - 0.01)
    x["broad"] = x.all_8 + x.all_32 + 0.25 * x.early_all
    x["focus"] = x.four_32 + 0.20 * x.part_four_32 + 0.05 * x.four_8
    for name in ("mode", "goal", "coefficient"):
        x[name] = [getattr(menu[k], name) for k in x.index]
    x = x.reset_index()

    def choose(s, cols):
        if s.empty:
            return asdict(Recipe("prior"))
        k = s.sort_values(cols, ascending=False, kind="stable").iloc[0].method
        return asdict(menu[k])

    eligible = x[x.eligible]
    compare = ["four_32", "part_four_32", "broad"]
    specs = {
        "selected": choose(eligible, compare),
        "balanced": choose(eligible, ["focus", "broad"]),
        "general": choose(x, ["broad", "four_32"]),
        "simple": choose(eligible[eligible["mode"].isin(SIMPLE)], compare),
        "unlimited": choose(x, compare),
    }
    for m in SCOPES:
        specs["by_" + m] = choose(eligible[eligible["mode"] == m], compare)
    x.to_csv(PLAN.parents[2] / "results" / "motif_development.csv", index=False)
    PLAN.write_text(json.dumps(specs, indent=2, sort_keys=True) + "\n")
    print(json.dumps(specs))


if __name__ == "__main__":
    select()
