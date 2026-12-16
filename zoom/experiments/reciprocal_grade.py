"""Reference evaluation of the sealed rankings and nested word displays."""

from collections import defaultdict

import numpy as np

from src.edge_data import digest
from src.reciprocal_grade import LABELS, Labels, compare, details, populations, summarize
from src.vertex_study import verify

from .common import write
from .reciprocal_display import NAMES, check, saved, settings, view
from .reciprocal_select import verify_model
from .rooted_data import files, load, tab
from .volume_data import gold


def scored():
    verify_model()
    for tag in ("TEST-READ", "DISPLAY-CODE", "DISPLAY", "GRADE-CODE"):
        verify(f"RECIPROCAL-{tag}.sha256")
    settings()
    info = defaultdict(list)
    targets = defaultdict(list)
    for (b, item), row in zip(files("test").items(), tab("reciprocal_display"), strict=True):
        x = load(b, item)
        if b != int(row["book"]) or digest(saved(b)) != row["sha256"]:
            raise ArithmeticError("Changed replies")
        with np.load(saved(b)) as pages:
            t = {k: pages[k] for k in pages.files}
        check(t, np.array([len(p.split()) for p in x.docs]))
        if not np.array_equal(t["start_rank"], x.ids):
            raise ArithmeticError("Starting order changed")
        ref = Labels.from_edition(x, gold(b))
        for k, r in ref.verify_sets().items():
            info[k].append(r)
        for k in NAMES:
            for tag, size in LABELS:
                show = view(t, k, tag, size)
                targets[k, tag, size].append(ref.grade(show))
    return (
        {k: np.concatenate(v) for k, v in info.items()},
        {k: np.concatenate(v) for k, v in targets.items()},
    )


def main():
    info, targets = scored()
    use = populations(info)
    expected = dict(primary=1861, four=480, one=459, corrected=1919, all=1953, all_four=509)
    if any(expected[k] != use[k].sum() for k in expected):
        raise ArithmeticError("Different evaluation cohort")
    if use["all_four"].sum() - targets["start", "rank", 512][use["all_four"], 0].sum() != 230:
        raise ArithmeticError("Previous four-source capacity changed")
    if np.any(~info["omitted"] & (targets["start", "rank", 512][:, 0] != 1)):
        raise ArithmeticError("Inconsistent prior capacity")
    data = []
    books = []
    checkrows = []
    for key, sel in use.items():
        checkrows.append(
            dict(
                subset=key,
                n=sel.sum(),
                available=info["mapped"][sel].sum(),
                qualifying=info["feasible"][sel].sum(),
                earlier=(~info["omitted"] & sel).sum(),
                needed=info["needed"][sel].sum(),
                excluded=info["missing"][sel].sum(),
            )
        )
    for (name, mode, size), v in targets.items():
        data.extend(summarize(info, v, name, mode, size))
        books.extend(details(info, v, name, mode, size))
    effects = compare(info, targets)
    print("diagnostics", len(data), len(books), len(effects), flush=True)
    write("reciprocal_cohorts", checkrows)
    write("reciprocal_scores", data)
    write("reciprocal_works", books)
    write("reciprocal_effects", effects)


if __name__ == "__main__":
    main()
