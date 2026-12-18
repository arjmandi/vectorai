"""Replay both length schedules against every archived identical-token class."""

import sys

import numpy as np

from src.edelweiss_pad import Schedule, flatten, profile
from src.guten import check
from src.jonquil import PARTS, Inputs
from src.lavender import ADAPTERS
from src.lilac import structure
from src.myrtle_data import Panel
from src.sumac_data import table
from src.velocity_store import check_seals

from .common import write
from .jonquil_read import read
from .lilac_inputs import dataset


def prepare(part):
    j = Inputs.load(part)
    old = Panel.load(part)
    schedule = Schedule.reconstruct(old, j.extra)
    check(j.base == schedule.base and np.array_equal(old.lookup, j.lookup[:, 0]))
    groups = schedule.inputs()
    questions = [old.lookup[list(t.values()), 0] for t in structure(dataset(part)).values()]
    ids = np.empty(len(schedule.width), "i")
    for number, g in enumerate(groups):
        ids[g] = number
    check(all(np.ptp(ids[q]) == 0 for q in questions))
    check(np.array_equal(np.sort(np.concatenate(questions)), np.sort(old.lookup[:, 0])))
    return j, schedule, {"all": groups, "question": questions}


def collect(part):
    j, s, groups = prepare(part)
    rows = []
    for mode in ADAPTERS:
        z = flatten(j.lookup, read(part, mode, j), len(s.width))
        for key, g in groups.items():
            r = profile(g, z, s.width, s.batch)
            rows.append(dict(part=part, reader=mode, inputs=key, **r))
    return rows, [dict(part=part, **r) for r in s.bounds()]


def execute(act):
    check(act in ("export", "verify"))
    check_seals("EDELWEISS-PAD-PLAN", "EDELWEISS-PAD-CODE", "JONQUIL-READ-CODE")
    if act == "verify":
        check_seals("EDELWEISS-PAD-CHECK")
    results = [collect(k) for k in PARTS]
    for tag, parts in zip(("repeated", "shapes"), zip(*results, strict=True), strict=True):
        records = sum(parts, [])
        name = "edelweiss_" + tag
        if act == "export":
            write(name, records)
        check(table(name) == [{k: str(v) for k, v in r.items()} for r in records])
        print(act, tag, len(records), flush=True)


if __name__ == "__main__":
    execute(*sys.argv[1:])
