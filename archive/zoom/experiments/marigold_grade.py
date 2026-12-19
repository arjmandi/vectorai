"""Independent book-level evaluation. The public replay uses only anonymous totals."""

import csv
import sys
from time import perf_counter as clock

import numpy as np

from src.data import RESULTS, key
from src.dill import Source
from src.guten import check
from src.marigold import CONDITIONS
from src.marigold_focus import OPTIONS
from src.marigold_grade import COVERAGE, FEATURES, copy_supply, flagged, trial, verify
from src.marigold_select import SHAPE, pick
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import tokens, write


def path(split):
    check(split in ("val", "test"))
    return RESULTS / ("marigold_" + split + "_books.npz")


def check_previous(t, split):
    """Independent confirmation against archived TULIP, DILL and POPPY counts."""
    with np.load(RESULTS / ("tulip_" + split + "_books.npz")) as f:
        check(np.array_equal(f["books"], t["books"]))
        check(["tulip." + k for k in f["names"].tolist()[:215]] == t["names"].tolist()[220:435])
        ref = f["totals"][:, :215, :, 0]
        check(np.array_equal(t["bookscores"][:, 0, 0, 220:435, :, 2], ref))
    if split == "test":
        with np.load(RESULTS / "dill_books.npz") as f:
            check(np.array_equal(f["books"], t["books"]))
            ids = np.r_[0:220, 435:441]
            check(f["names"].tolist() == t["names"][ids].tolist())
            check(np.array_equal(f["totals"][..., 2], t["bookscores"][:, 0, 0, :, :, 2][:, ids]))
            check(
                np.allclose(
                    f["bound"].sum(0)[..., :2], t["sum"][0, 0, ids, :, 13:15], atol=1e-8, rtol=0.0
                )
            )
    check((t["bookscores"][:, :, :, :441, :, 2] == t["bookscores"][:, :1, :1, :441, :, 2]).all())


def grade(split):
    from .camellia_check import answer_data
    from .guten_capture import load
    from .guten_data import catalog, inputs
    from .guten_enroll import targets
    from .guten_marks import labels
    from .marigold_choose import output
    from .marigold_inputs import NAMES, ORDERED, cases, enroll, ledger

    groups = enroll(split)
    meta = catalog(split)
    truth = labels(split)
    refs = answer_data(meta)
    chosen = ledger("marigold_" + split + "_choices")
    books = []
    totals = []
    floors = []
    ceilings = []
    y = np.zeros((*SHAPE, 3, len(FEATURES)))
    for j, (m, r, items) in enumerate(zip(meta, chosen, groups, strict=True)):
        start = clock()
        book = int(m["book"])
        f = output(book)
        check(m["book"] == r["book"] and r["input"] == m["input"] and digest(f) == r["sha"])
        with np.load(f) as z:
            choice = dict(z)
        check(choice["names"].tolist() == NAMES and choice["models"].tolist() == list(CONDITIONS))
        check(choice["terms"].tolist() == list(OPTIONS))
        shelf, _, task = targets(m, truth)
        source = Source.make(shelf, tokens)
        prefix = flagged(shelf, source.guard)
        _, regions = load(m)
        options = cases(m, j, items)
        offset = np.r_[0, np.cumsum(choice["sizes"].sum(1))]
        check(offset[-1] == len(choice["loc"]) and len(offset) == 31)
        a = np.zeros_like(y)
        supply = []
        upper = []
        raw = inputs(m)
        for i, ((g, first), question, (address, ref), spans) in enumerate(
            zip(options, raw.questions, sorted(refs[book]), task.spans, strict=True)
        ):
            check(key(question) == address and np.array_equal(g.widths, choice["sizes"][i]))
            check(np.array_equal(first, choice["fixed"][i]))
            copy = copy_supply(source, regions, i)
            selected = choice["routes"][i]
            loc = choice["loc"][offset[i] : offset[i + 1]]
            result, v, cap = trial(
                source,
                prefix,
                g,
                first,
                selected,
                loc,
                tokens(question),
                tokens(ref),
                spans,
                copy,
                ORDERED,
            )
            a += result
            supply.append(v)
            upper.append(cap)
        check(len(upper) == 30)
        totals.append(a[..., :3].copy())
        floors.append(np.sum(supply, axis=0))
        ceilings.append(np.sum(upper, axis=0))
        books.append(book)
        y += a
        print(j + 1, book, int(offset[-1]), round(clock() - start, 3), flush=True)
    t = dict(
        books=np.array(books),
        names=np.array(NAMES),
        models=np.array(CONDITIONS),
        options=np.array(OPTIONS),
        counts=np.array(COVERAGE),
        fields=np.array(FEATURES),
        bookscores=np.stack(totals),
        sum=y,
        coverage=np.stack(floors),
        upper=np.stack(ceilings),
    )
    verify(t)
    check_previous(t, split)
    return t


def replay(split):
    with np.load(path(split)) as f:
        t = dict(f)
    verify(t)
    check_previous(t, split)
    check(t["models"].tolist() == list(CONDITIONS) and t["options"].tolist() == list(OPTIONS))
    if split == "val":
        named = pick(t["bookscores"], t["names"].tolist())
        with (RESULTS / "marigold_choice.csv").open() as f:
            for a, b in zip(named, csv.DictReader(f), strict=True):
                check(all(str(v) == b[k] for k, v in a.items()))
    return t


def run(split, action):
    check(action in ("export", "replay"))
    check_seals(
        "MARIGOLD-GRADE-CODE",
        "MARIGOLD-CORE",
        "MARIGOLD-PLAN",
        "MARIGOLD-FOCUS",
        "MARIGOLD-CHOOSE-CODE",
        "MARIGOLD-FIT-PLAN",
        "MARIGOLD-DECISION-PLAN",
        "MARIGOLD-INPUT-CODE",
        "MARIGOLD-" + split.upper() + "-CHOICES",
        "DILL-CORE",
        "DILL-BOOKS",
        "DILL-GRADE-CODE",
        "GUTEN-MATCH",
        "TULIP-GRADE-CODE",
        "TULIP-SELECTED",
        "TULIP-GRADED",
        "CAMELLIA-CODE",
    )
    if split == "test":
        check_seals("MARIGOLD-SELECTED")
    if action == "export":
        t = grade(split)
        print(save(path(split), t))
        if split == "val":
            check(not (RESULTS / "marigold_choice.csv").exists())
            write("marigold_choice", pick(t["bookscores"], t["names"].tolist()))
    else:
        check_seals("MARIGOLD-SELECTED" if split == "val" else "MARIGOLD-GRADED")
    t = replay(split)
    print(split, action, len(t["books"]), path(split).stat().st_size)


if __name__ == "__main__":
    run(*sys.argv[1:])
