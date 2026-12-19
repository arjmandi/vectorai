"""Verify every placed excerpt against both physical and character-level source marks."""

import sys
from time import perf_counter as clock

import numpy as np

from src.acacia_decision import forecast_names, names, row, validate
from src.acacia_grade import grade, inspect, pack
from src.data import RESULTS
from src.guten import check
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .acacia_decision import name, open_record
from .acacia_fit import fixed, key, outcomes, read, selected
from .acacia_inputs import SIZE, books, offer, stem
from .guten_data import catalog


def file(part):
    check(part in SIZE)
    return RESULTS / ("acacia_" + part + "_books.npz")


def restore(part):
    with np.load(file(part)) as z:
        d = inspect(dict(z), part)
    check(d["books"].tolist() == [int(b["book"]) for b in catalog(part)])
    check(int(d["pick"]) == selected())
    return d


def run(part, act):
    from .guten_enroll import labels, targets

    check(part in SIZE and act in ("export", "verify"))
    fixed()
    k = "ACACIA-" + part.upper()
    check_seals(
        "ACACIA-DECISION-CORE",
        "ACACIA-DECISION-CODE",
        "ACACIA-GRADE-CORE",
        "ACACIA-GRADE-CODE",
        k + "-INPUTS",
        k + "-FIT",
        k + "-PLACED",
    )
    if act == "verify":
        check_seals(k + "-GRADED")
    if part == "test":
        check_seals("ACACIA-VAL-GRADED")
    pick = selected()
    census, estimates, actions = (table(f(part)) for f in (stem, key, name))
    check(len(census) == SIZE[part] * 30 and len(estimates) == len(actions) == SIZE[part])
    truth = labels(part)
    t = clock()
    records = []
    order = []
    for j, (meta, _, shelf, guard, questions) in enumerate(books(part)):
        b = int(meta["book"])
        order.append(b)
        check(meta["split"] == part and int(estimates[j]["book"]) == int(actions[j]["book"]) == b)
        check(meta["input"] == actions[j]["input"])
        ptr, raw = read(part, estimates[j])
        d = open_record(part, actions[j])
        check(np.array_equal(d["ptr"], ptr))
        _, refs, task = targets(meta, truth)
        items = []
        for i, slots in enumerate(questions):
            c = census[30 * j + i]
            check(int(c["question"]) == i and int(c["book"]) == b)
            r = offer(shelf, guard, slots)
            check(r.fingerprint() == c["sha"])
            v = validate(r, row(d, i), raw[ptr[i] : ptr[i + 1]], pick)
            hit = outcomes(r, task.spans[i], refs[i].target)
            items.append(grade(r, v, hit, pick))
        check(len(items) == 30)
        records.append(pack(items))
        print(part, act, b, j + 1, round(clock() - t, 3), flush=True)
    data = dict(
        books=np.array(order, "i"),
        pick=np.array(pick, "i"),
        labels=np.array(forecast_names(pick)),
        methods=np.array(names(pick)),
        **pack(records),
    )
    inspect(data, part)
    check(act == "export" or file(part).exists())
    h = save(file(part), data)
    restore(part)
    print(part, act, len(records), h, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
