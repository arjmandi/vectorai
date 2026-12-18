"""Commit every available display choice and every numerical forecast before scoring."""

import sys
from time import perf_counter as clock

import numpy as np

from src.acacia_decision import forecast_names, place, predictions, stack, validate
from src.guten import check
from src.sumac_data import table
from src.tamarind import fingerprint
from src.tulip import digest, save
from src.velocity_store import check_seals

from .acacia_features import HOME, commit
from .acacia_fit import fixed, key, read, selected
from .acacia_inputs import books, offer, stem


def file(part, book):
    return HOME / (part + "_placed_" + str(int(book)) + ".npz")


def name(part):
    return "acacia_" + part + "_placed"


def open_record(part, r):
    check_seals("ACACIA-" + part.upper() + "-PLACED")
    f = file(part, r["book"])
    check(digest(f) == r["sha"])
    with np.load(f) as z:
        a = dict(z)
    check(fingerprint(*(a[k] for k in sorted(a))) == r["values"])
    return a


def run(part, act):
    check(part in ("val", "test") and act in ("export", "verify"))
    fixed()
    check_seals("ACACIA-DECISION-CORE", "ACACIA-DECISION-CODE")
    if part == "test":
        check_seals("ACACIA-VAL-PLACED")
    if act == "verify":
        check_seals("ACACIA-" + part.upper() + "-PLACED")
    pick = selected()
    programs = forecast_names(pick)
    t = clock()
    prior = table(key(part))
    census = table(stem(part))
    results = []
    for j, ((meta, _, shelf, guard, questions), reference) in enumerate(
        zip(books(part), prior, strict=True)
    ):
        check(int(meta["book"]) == int(reference["book"]))
        ptr, raw = read(part, reference)
        entries = []
        elapsed = np.zeros(4)
        for i, slots in enumerate(questions):
            s = clock()
            r = offer(shelf, guard, slots)
            check(r.fingerprint() == census[30 * j + i]["sha"])
            p = raw[ptr[i] : ptr[i + 1]]
            mid = clock()
            v = predictions(r.outcome, p, pick)
            intervene = clock()
            z = place(r, v)
            end = clock()
            entries.append(validate(r, z, p, pick))
            elapsed += np.diff([s, mid, intervene, end, clock()])
        d = stack(entries)
        check(np.array_equal(d["ptr"], ptr))
        f = file(part, meta["book"])
        check(f.exists() or act == "export")
        h = save(f, d)
        results.append(
            dict(
                book=meta["book"],
                input=meta["input"],
                source=reference["grid"],
                n=len(questions),
                views=len(raw),
                forecasts=len(programs),
                methods=len(programs) * 3,
                screens=len(programs) * 9 * len(questions),
                values=fingerprint(*(d[k] for k in sorted(d))),
                sha=h,
                bytes=f.stat().st_size,
                menu_seconds=elapsed[0],
                flow_seconds=elapsed[1],
                placement_seconds=elapsed[2],
                audit_seconds=elapsed[3],
            )
        )
        print(
            part,
            act,
            j,
            meta["book"],
            len(raw),
            round(elapsed.sum(), 3),
            round(clock() - t, 2),
            flush=True,
        )
    commit(name(part), results, act)


if __name__ == "__main__":
    run(*sys.argv[1:])
