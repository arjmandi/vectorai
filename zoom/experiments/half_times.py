"""Recheck, quote and price the live six-layer answers beside their alternatives."""

import csv
import sys

import numpy as np

from src.absence_live import reply
from src.data import RESULTS
from src.half import BLOCKS, NAMES

from .absence_data import entries
from .absence_offer import load
from .absence_service import workload
from .absence_times import Reference, difference, quality, read, timings
from .common import write
from .half_clock import ARMS
from .half_grade import choices


class Check:
    def __init__(self, split, data, ids):
        self.split = split
        self.data = data
        self.ids = ids
        self.thresholds = choices(0)
        self.old = Reference(0, split, data, ids)

    def expected(self, arm):
        if arm not in NAMES:
            texts, d = self.old.expected(arm)
            return texts, d * 4
        choice = self.thresholds[arm]
        saved = load(0, self.split, choice.writer)
        return [reply(saved[i], self.data[i].text, choice) for i in self.ids], np.full(
            len(self.ids), len(BLOCKS)
        )


def grade(phase, job="half", methods=ARMS, inspector=Check):
    prefix = f"{job}_{phase}"
    timing = {}
    with (RESULTS / f"{prefix}_service.csv").open() as f:
        for record in csv.DictReader(f):
            timing.setdefault((int(record["run"]), record["arm"]), []).append(record)
    ids, _, _ = workload("open", phase)
    split = "check" if phase == "pilot" else "test"
    raw = list(entries(0, split))
    selected = [raw[i] for i in ids]
    ref = inspector(split, raw, ids)
    turns = (0,) if phase == "pilot" else (0, 1)
    summary = []
    marks = {}
    same = {}
    arrays = {}
    n = len(ids)
    for run in turns:
        heavy, _, _ = read(job, phase, run, "many", n)
        full = [int(x["available"]) for x in timing[run, "many"]]
        for arm in methods:
            block = timing[run, arm]
            answers, observed, digests = read(job, phase, run, arm, n)
            if digests != [r["sha256"] for r in block]:
                raise ArithmeticError("Timer signature mismatch")
            if [int(x["available"]) for x in block] != full:
                raise ArithmeticError("Different tokenization")
            if arm in NAMES and [int(x["useful"]) * 2 for x in block] != full:
                raise ArithmeticError("Fixed depth error")
            expected, depths = ref.expected(arm)
            previous = read(job, phase, 0, arm, n)[0] if run else answers
            q, score = quality(selected, answers)
            marks[run, arm] = q
            same[run, arm] = difference(answers, heavy)
            arrays[f"{run}_{arm}"] = np.column_stack([score, observed]).astype("B")
            counts = {
                field: sum(int(r[field]) for r in block)
                for field in (
                    "useful",
                    "padded",
                    "available",
                    "calls",
                    "readouts",
                    "response_bytes",
                )
            }
            summary.append(
                dict(
                    arm=arm,
                    run=run,
                    n=n,
                    restore_s=block[0]["load_s"],
                    serve_s=block[-1]["cumulative_s"],
                    total_s=block[-1]["total_s"],
                    repeat_changes=difference(answers, previous),
                    quote_changes=difference(answers, expected),
                    price_changes=int((observed != depths).sum()),
                    changed_full=same[run, arm],
                    **q,
                    **counts,
                )
            )
    write(prefix + "_details", summary)
    np.savez_compressed(RESULTS / f"{prefix}_live.npz", **arrays)
    ratios = timings(timing, marks, "many", methods, same)
    write(prefix + "_times", ratios)
    for r in ratios:
        print(
            r["arm"],
            round(r["total_s"], 3),
            round(100 * r["f1"], 2),
            round(r["fast"], 3),
            flush=True,
        )


if __name__ == "__main__":
    grade(sys.argv[1])
