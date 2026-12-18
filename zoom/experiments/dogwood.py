"""Freeze independent and nested preservation options, then audit each against the text."""

import sys
from time import perf_counter as clock

import numpy as np

from src.acacia_decision import row
from src.acacia_grade import pack
from src.data import RESULTS
from src.dogwood import FILTERS, READERS, decision, grade
from src.guten import check
from src.sumac_data import table
from src.tamarind import fingerprint
from src.tulip import save
from src.velocity_store import check_seals

from .acacia_decision import name, open_record
from .acacia_fit import outcomes, selected
from .acacia_inputs import SIZE, books, offer, stem
from .guten_data import catalog


def file(part, phase):
    check(part in SIZE and phase in ("placed", "graded"))
    return RESULTS / f"dogwood_{part}_{phase}.npz"


def restore(part, phase):
    check_seals("DOGWOOD-" + part.upper() + "-" + phase.upper())
    with np.load(file(part, phase)) as z:
        a = dict(z)
    check(a["books"].tolist() == [int(x["book"]) for x in catalog(part)])
    check(a["readers"].tolist() == list(READERS) and a["filters"].tolist() == list(FILTERS))
    return a


def digest(arrays):
    result = fingerprint(*(arrays[k] for k in sorted(arrays)))
    return np.frombuffer(bytes.fromhex(result), "u1")


def run(part, phase, act):
    check(part in SIZE and phase in ("placed", "graded") and act in ("export", "verify"))
    base = "DOGWOOD-" + part.upper() + "-"
    check_seals(
        "DOGWOOD-PLAN",
        "DOGWOOD-CORE",
        "DOGWOOD-CODE",
        "ACACIA-DECISION-PLAN",
        "ACACIA-" + part.upper() + "-INPUTS",
        "ACACIA-" + part.upper() + "-PLACED",
    )
    if part == "test":
        check_seals("DOGWOOD-VAL-GRADED")
    if act == "verify":
        check_seals(base + phase.upper())
    t = clock()
    pick = selected()
    census = table(stem(part))
    readings = table(name(part))
    scored = phase == "graded"
    if scored:
        from .guten_enroll import labels, targets

        earlier = restore(part, "placed")
        truth = labels(part)
    order = []
    data = []
    for j, (meta, _, shelf, guard, questions) in enumerate(books(part)):
        b = int(meta["book"])
        order.append(b)
        check(int(readings[j]["book"]) == b and readings[j]["input"] == meta["input"])
        original = open_record(part, readings[j])
        if scored:
            _, marks, task = targets(meta, truth)
        records = []
        for i, slots in enumerate(questions):
            r = offer(shelf, guard, slots)
            check(r.fingerprint() == census[30 * j + i]["sha"])
            v = decision(r, row(original, i), pick)
            stored = {k: a for k, a in v.items() if k != "opportunity"}
            stored["sha"] = digest(v)
            if scored:
                for k, x in stored.items():
                    check(np.array_equal(earlier[k][j, i], x))
                hit = outcomes(r, task.spans[i], marks[i].target)
                records.append(grade(v, hit))
            else:
                records.append(stored)
        check(len(records) == 30)
        data.append(pack(records))
        print(part, phase, act, b, j + 1, round(clock() - t, 3), flush=True)
    check(len(order) == SIZE[part] and (act == "export" or file(part, phase).exists()))
    h = save(
        file(part, phase),
        dict(
            books=np.array(order, "i"),
            readers=np.array(READERS),
            filters=np.array(FILTERS),
            **pack(data),
        ),
    )
    print(part, phase, act, h, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
