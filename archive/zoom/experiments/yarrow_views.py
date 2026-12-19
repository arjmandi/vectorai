"""Reopen sealed book views. Reproduce earlier outcomes before attributing any losses."""

import sys

import numpy as np

from src.data import RESULTS
from src.guten import check
from src.tulip import save
from src.velocity_store import check_seals
from src.yarrow_views import FIELDS, SequenceIndex, curve
from src.yarrow_viewstats import panel

from .common import write
from .reader_replay import compare, records


def previous(part):
    from src.marigold_select import keys, option_sets

    with np.load(RESULTS / f"marigold_{part}_books.npz") as f:
        labels = f["names"].tolist()
        books = f["books"]
        raw = f["bookscores"][..., 2].reshape(len(books), -1, 3)
    methods = keys(labels)
    flags = option_sets(labels)
    choice = next(r for r in records("marigold_choice") if r["group"] == "transport")
    j = int(choice["index"])
    check(methods[j] == choice["name"] and j == 17132)
    return raw, dict(
        books=books,
        names=np.array(methods),
        primary=np.asarray(j),
        control=flags["control"],
        ordered=flags["ordered"],
    )


def capture(part, meta):
    from src.azalea_scope import Guard
    from src.marigold_menu import expand
    from src.tulip import digest

    from .guten_data import catalog
    from .guten_enroll import targets
    from .guten_marks import labels
    from .marigold_choose import output
    from .marigold_inputs import NAMES, cases, enroll

    sources = enroll(part)
    truth = labels(part)
    with np.load(RESULTS / "yarrow.npz") as f:
        which = f["split"] == part
        check(np.array_equal(f["order"][which], meta["books"]))
        counts = f["counts"][which]
        minimum = f["minimum"][which]
    n = len(sources)
    total = np.zeros((n, 2, len(meta["names"]), 3), "u1")
    summaries = np.zeros((n, 2, len(FIELDS), 3), "u1")
    files = records(f"marigold_{part}_choices")
    for j, (book, record, stamp) in enumerate(zip(catalog(part), sources, files, strict=True)):
        check(book["book"] == stamp["book"] and int(book["book"]) == meta["books"][j])
        f = output(int(book["book"]))
        check(digest(f) == stamp["sha"] and stamp["input"] == book["input"])
        with np.load(f) as z:
            check(z["names"].tolist() == NAMES)
            fixed, selected, sizes = z["fixed"], z["routes"], z["sizes"]
        shelf, marks, task = targets(book, truth)
        guard = Guard.from_shelf(shelf)
        seq = SequenceIndex(shelf)
        for i, ((g, first), mark, spans) in enumerate(
            zip(cases(book, j, record), marks, task.spans, strict=True)
        ):
            check(np.array_equal(first, fixed[i]) and np.array_equal(g.widths, sizes[i]))
            decision = expand(first, selected[i]).reshape(-1, 3).astype("i")
            check(bool(spans) == bool(counts[j, i, 0]))
            check(min((b - a for a, b, _ in spans), default=0) == minimum[j, i])
            items = [spans]
            if not spans:
                extra = seq.matches(mark.target)
                check(len({p for _, _, p in extra}) == counts[j, i, 3])
                if extra:
                    items.append(extra)
            for k, required in enumerate(items):
                trace, hits = curve(
                    g, guard, required, decision, int(meta["primary"]), meta["ordered"]
                )
                summaries[j, k] += trace.astype("u1")
                total[j, k] += hits.astype("u1")
        print(part, j + 1, total[j, 0, int(meta["primary"])].tolist(), summaries[j, 1, 0, 0])
    return dict(**meta, count=total, summary=summaries)


def run(part, action):
    check(action in ("export", "verify", "replay") and part in ("val", "test"))
    check_seals(
        "YARROW-RESULTS",
        "YARROW-CORE",
        "YARROW-VIEWS-PLAN",
        "YARROW-VIEWS-CORE",
        "YARROW-VIEWS-CODE",
        "MARIGOLD-SELECTED",
        "MARIGOLD-GRADED",
        f"MARIGOLD-{part.upper()}-CHOICES",
    )
    if action != "export":
        check_seals(f"YARROW-{part.upper()}-VIEWS")
    base = f"yarrow_{part}_views"
    f = RESULTS / (base + ".npz")
    raw, meta = previous(part)
    if action == "replay":
        with np.load(f) as reader:
            data = dict(reader)
        check(all(np.array_equal(data[k], v) for k, v in meta.items()))
    else:
        data = capture(part, meta)
    check(np.array_equal(raw, data["count"][:, 0]))
    print("verified historical screens", raw.size)
    out = panel(part, data)
    if action == "export":
        check(not f.exists() and all(not (RESULTS / f"{base}_{k}.csv").exists() for k in out))
    if action != "replay":
        print(save(f, data))
    for k, values in out.items():
        name = base + "_" + k
        if action == "export":
            write(name, values)
        print(action, name, compare(records(name), values))


if __name__ == "__main__":
    run(*sys.argv[1:])
