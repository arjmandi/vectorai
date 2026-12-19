"""Choose on titles 16 to 23 the three-view and the locked display decisions."""

import json

import numpy as np
import pandas as pd

from src.dictionary_index import ranked, take

from .acquire_eval import Measure
from .common import write
from .dictionary_data import FOLDER, read
from .dictionary_fit import GROUPS, score
from .hop_data import titles
from .hop_eval import Evidence
from .race_panel import Panel
from .volume_data import full, gold
from .word_limits import full_labels

PRICES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)
PLAN = FOLDER / "decision.json"
POINTS = ("p8", "p32", "w1024", "fraction8", "p512", "fraction512")
MODES = ("single", "nested")


def controls(j):
    candidates = read(j, blocks=(), controls=True)
    for name, ids in candidates.controls.items():
        rank = np.arange(ids.shape[1]) + 1.0
        yield "raw_" + name, ids, np.broadcast_to(-np.log(rank), ids.shape)
    for name in GROUPS:
        yield name, candidates.ids, -np.logaddexp(0.0, -np.load(score(name, j)).astype("d"))


def priority(base, cost, price):
    return base - price * np.log(cost)


def receipt(ids, raw, pr):
    return take(ids, ranked(raw)[:, :32]), take(ids, ranked(pr)[:, :32])


class Evaluation(Panel):
    def __init__(self, j):
        self.j = j
        self.x = full(j)
        self.n = len(self.x["questions"])
        y = gold(j)
        self.meta = e = Evidence(self.x, y)
        groups = e.subsets("volume")
        self.subsets = (
            {k: v for k, v in groups.items() if k not in ("strict", "all")} if j != 37 else {}
        )
        self.subsets.update(corrected=e.aligned, denominator=np.ones(self.n, bool))
        labels = full_labels(self.x, y)
        self.required = e.needed[:, None]
        self.words = labels["words"]
        self.all_bits = labels["hits"]
        self.ev = Measure(j)
        np.testing.assert_array_equal(self.ev.lengths[:-1], self.words)
        np.testing.assert_array_equal(e.needed, labels["needed"])

    def assign(self, ids):
        self.ids = ids
        self.cost = self.words[ids]
        self.hit = take(self.all_bits, ids)
        if (
            self.cost.min() < 1
            or (ids < 0).any()
            or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0)
        ):
            raise ValueError("Invalid proposal")

    def primary(self, raw, pr):
        rec = receipt(self.ids, raw, pr)
        val = self.ev.evaluate(*rec)
        bits = np.bitwise_count(np.bitwise_or.reduce(self.hit, axis=1))
        if self.ev.use.any():
            use = self.ev.use
            val.update(
                p512=(bits[use] == self.required[use, 0]).mean(),
                fraction512=(bits[use] / self.required[use, 0]).mean(),
            )
        else:
            val.update(p512=np.nan, fraction512=np.nan)
        return val


def summarize(table):
    x = table.copy()
    x["three"] = x[["p8", "p32", "w1024"]].mean(1)
    x["views"] = (x["single_reward"] + x["nested_reward"]) / 2
    return x


def family(name):
    if name.startswith("raw_"):
        return "raw"
    return "field" if "heat" in GROUPS[name] else "direct"


def choose(a):
    spec = {}
    out = []
    for rule in ("three", "views"):
        order = a.sort_values(
            [rule, "method", "price"], ascending=[False, True, True], kind="stable"
        )
        keep = order.drop_duplicates("method").copy()
        keep["rule"] = rule
        keep["family"] = [family(t) for t in keep.method]
        spec[rule] = dict(
            winner=keep.method.iloc[0],
            **{name: v.method.iloc[0] for name, v in keep.groupby("family", sort=False)},
            price={k: float(v) for k, v in zip(keep.method, keep.price, strict=True)},
        )
        out.append(keep)
    return spec, pd.concat(out, ignore_index=True)


def validation():
    records = []
    for j in titles("val"):
        subject = Evaluation(j)
        for name, ids, logits in controls(j):
            subject.assign(ids)
            for price in PRICES:
                pr = priority(logits, subject.cost, price)
                entry = subject.primary(logits, pr)
                for mode in MODES:
                    val = subject.development(pr, mode)
                    entry.update(
                        {
                            f"{mode}_{key}": val[key]
                            for key in ("complete", "fraction", "reward", "words")
                        }
                    )
                records.append(dict(book=j, method=name, price=price, **entry))
        print(j, len(records), flush=True)
    write("dictionary_choices_books", records)
    a = (
        pd.DataFrame(records)
        .drop(columns="book")
        .groupby(["method", "price"], as_index=False)
        .mean()
    )
    a = summarize(a)
    write("dictionary_choices", a.to_dict("records"))
    spec, top = choose(a)
    write("dictionary_choices_winners", top.to_dict("records"))
    PLAN.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
    for rule in spec:
        print(rule, spec[rule]["winner"], flush=True)
        print(
            top[top.rule == rule][
                [
                    "method",
                    "price",
                    "p8",
                    "p32",
                    "w1024",
                    "three",
                    "single_complete",
                    "nested_complete",
                    "views",
                ]
            ]
            .head(10)
            .round(5)
            .to_string(index=False),
            flush=True,
        )


if __name__ == "__main__":
    validation()
