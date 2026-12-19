"""Lock development thresholds separately; check every final grade with the public scorer."""

import csv
import sys
import tempfile
from dataclasses import asdict

import numpy as np

from src.absence import HOME
from src.absence_decision import PEAK, tune
from src.data import RESULTS
from src.half import NAMES

from .absence_data import entries
from .absence_grade import Decision, groups, reply_stats, summary
from .absence_judge import evaluator, source, validate
from .absence_offer import load
from .common import write


def choose(fold):
    examples = list(entries(fold, "dev"))
    decisions = []
    for name in NAMES:
        key = "half_" + name
        raw = load(fold, "dev", key)
        many = name.endswith("many")
        cut, score = tune(examples, raw, many)
        d = Decision(name, key, many, PEAK, cut)
        decisions.append(dict(fold=fold, n=len(raw), **asdict(d), dev_f1=score))
    write(f"half_{fold}_decision", decisions)


def choices(fold):
    with (RESULTS / f"half_{fold}_decision.csv").open() as f:
        selected = {
            r["method"]: Decision(
                r["method"], r["writer"], r["many"] == "True", r["key"], float(r["cut"])
            )
            for r in csv.DictReader(f)
        }
    if tuple(selected) != NAMES:
        raise ValueError("Missing or repeated choice")
    return selected


def grade(fold, oracle):
    examples = list(entries(fold, "test"))
    selected = choices(fold)
    ids, _, _ = groups(examples)
    arrays = {}
    judge = []
    rows = []
    with tempfile.TemporaryDirectory(dir=HOME) as tmp:
        gold = source(fold, tmp)
        for key, d in selected.items():
            raw = load(fold, "test", d.writer)
            actual = []
            values = []
            for v, x in zip(raw, examples, strict=True):
                actual.append(v.answer(x.text, d.cut, d.key, d.many))
                values.append(reply_stats(x, v.quote(x.text, d.many), v, d.key, d.cut, d.many))
            data = np.asarray(values, "i")
            arrays[key] = data[:, :6].astype("B")
            rates = summary(data)
            expected = np.asarray([rates[k] for k in ("precision", "recall", "f1")])
            judge.append(dict(fold=fold, method=key, **validate(oracle, gold, actual, expected)))
            for label, ix in ids.items():
                if len(ix):
                    rows.append(dict(fold=fold, method=key, group=label, **summary(data[ix])))
    np.savez_compressed(RESULTS / f"half_{fold}_paired.npz", **arrays)
    write(f"half_{fold}_judge", judge)
    print(fold, len(rows), max(t["diff"] for t in judge), flush=True)
    return rows


def combine(rows):
    results = []
    for tag in ("all", "distinct", "multiple_values", "one_value"):
        for name in NAMES:
            pool = [r for r in rows if r["method"] == name and r["group"] == tag]
            if {r["fold"] for r in pool} != set(range(10)) or len(pool) != 10:
                raise ValueError("Missing fold or group")
            vals = {}
            for k in pool[0]:
                if k in ("method", "group", "fold"):
                    continue
                op = np.mean if k in ("precision", "recall", "f1", "tnr", "em", "strict") else sum
                vals[k] = op([r[k] for r in pool])
            results.append(dict(group=tag, method=name, **vals))
    return results


def main():
    for fold in range(10):
        choices(fold)
    ref = evaluator()
    rows = [r for k in range(10) for r in grade(k, ref)]
    write("half_detail", rows)
    data = combine(rows)
    write("half_grade", data)
    for r in data:
        if r["group"] == "all":
            print(r["method"], *(round(100 * r[t], 3) for t in ("f1", "em", "strict")), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["grade"]:
        main()
    elif sys.argv[1] == "choose":
        for job in sys.argv[2:]:
            choose(int(job))
    else:
        raise ValueError("Choose or grade")
