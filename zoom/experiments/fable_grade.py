"""Grade only frozen masks. Public records hold sums by story and cohort."""

import sys
from contextlib import ExitStack
from time import perf_counter as clock

import numpy as np

from src.data import RESULTS
from src.fable import WIDTH, bitset, check
from src.fable_model import BUDGETS
from src.fable_view import MODES, charges, methods
from src.velocity_store import check_seals

from .emphasis_write import store_csv
from .fable_data import COUNTS, catalog, inputs, key, same, sealed
from .fable_display import address, choices, modes, name, record, tag
from .reader_replay import records

METRICS = ("complete", "fraction", "hit", "words", "lost", "dropped", "sections")


def other_questions(split):
    return {
        key(same(q)) for sp in COUNTS if sp != split for r in catalog(sp) for q in inputs(r).queries
    }


def cohorts(grade, queries, other):
    rows = grade["questions"]
    check(len(queries) == len(rows))
    return dict(
        all=np.ones(len(rows), bool),
        multiple=np.array([len(x["evidence"]) > 1 for x in rows]),
        single=np.array([len(x["evidence"]) == 1 for x in rows]),
        implicit=np.array([x["explicit"].lower().strip() == "implicit" for x in rows]),
        prediction=np.array([x["kind"].lower().strip() == "prediction" for x in rows]),
        distinct=np.array([key(same(q)) not in other for q in queries]),
        **{"origin_" + grade["origin"]: np.ones(len(rows), bool)},
    )


def values(masks, words, cap, truth, nested):
    q = len(masks)
    check(truth.shape == (q,) and np.all(truth > 0))
    check(truth.dtype == np.uint64 and int(truth.max()) < 1 << len(words))
    count, lost = charges(masks, words, cap, nested)
    common = masks & truth[:, None]

    def bits(x):
        return np.fromiter((int(t).bit_count() for t in x.ravel()), dtype=int).reshape(x.shape)

    recovered = bits(common)
    required = bits(truth)
    price = np.fromiter(
        (sum(int(c) for i, c in enumerate(words) if int(mask) & (1 << i)) for mask in truth),
        dtype=int,
    )
    full = common == truth[:, None]
    possible = (price[:, None] <= cap) & (required[:, None] <= WIDTH)
    check(np.all(full <= possible))
    if nested:
        check(np.all(np.diff(recovered, axis=1) >= 0))
    return dict(
        complete=full,
        fraction=recovered / required[:, None],
        hit=common != 0,
        words=count,
        lost=lost,
        dropped=lost > 0,
        sections=bits(masks),
        ceiling=possible,
    )


def compress(v, groups):
    table = np.stack(list(v.values()), axis=-1).astype(float)
    check(np.isfinite(table).all())
    for key_name, sel in groups.items():
        total = int(sel.sum())
        if not total:
            continue
        row = table[sel].sum(axis=0)
        for k, r in enumerate(row):
            yield dict(group=key_name, slot=k, n=total, **dict(zip(v, r, strict=True)))


def grades(split):
    check(split in ("val", "test"))
    check_seals(
        "FABLE-PLAN",
        "FABLE-TEST",
        "FABLE-FIT-PLAN",
        "FABLE-DATA",
        "FABLE-DISPLAY",
        "FABLE-GRADE",
        "FABLE-ANALYSIS",
        *(tag(b, split) for b in BUDGETS),
    )
    output = RESULTS / f"fable_{split}_grades.csv.gz"
    check(not output.exists())
    start = clock()
    menu = {b: methods(b, choices(b, split)) for b in BUDGETS}
    checks = {
        (b, r["story"], r["mode"]): r for b in BUDGETS for r in records(name(b, split) + "_views")
    }
    other = other_questions(split)
    rows = []
    with ExitStack() as stack:
        plans = {b: stack.enter_context(np.load(address(b, split))) for b in BUDGETS}
        for j, meta in enumerate(catalog(split)):
            story = meta["story"]
            source = inputs(meta)
            word = np.array([len(t.split()) for t in source.sections])
            grade = sealed(meta, "answers")
            truth = np.array([bitset(t["evidence"]) for t in grade["questions"]], "u8")
            group = cohorts(grade, source.queries, other)
            check(int((~group["distinct"]).sum()) == int(meta["cross_question"]))
            for b in BUDGETS:
                for mode in modes(split):
                    loaded = plans[b][f"{story}_{mode}"]
                    proof = checks.pop((b, story, mode))
                    check(proof["sha"] == record(loaded) and proof["input"] == meta["input"])
                    check(loaded.shape == (len(menu[b]), len(truth), 3))
                    for key_name, masks in zip(menu[b], loaded, strict=True):
                        v = values(masks, word, MODES[mode], truth, key_name != "path_fresh")
                        rows.extend(
                            dict(
                                split=split, story=story, budget=b, mode=mode, method=key_name, **u
                            )
                            for u in compress(v, group)
                        )
            print(split, j + 1, len(rows), round(clock() - start, 3), flush=True)
    check(not checks)
    store_csv(output, rows)


if __name__ == "__main__":
    check(len(sys.argv) == 2)
    grades(sys.argv[1])
