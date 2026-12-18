"""A marked display is graded exactly as in the earlier answer study, after commitment."""

import sys
from time import perf_counter as clock

import numpy as np

from src.azalea_scope import Guard, marker
from src.data import key
from src.freesia_grade import METRICS
from src.guten import WIDTHS, check
from src.poppy_store import PER, SPLITS, address, graph, inventory
from src.tulip import save
from src.velocity_store import check_seals

from .camellia_check import answer_data
from .common import tokens, write
from .freesia_grade import OUT
from .guten_data import catalog
from .guten_enroll import targets
from .guten_marks import labels
from .peony_check import compute
from .poppy_inputs import REGISTERED, bundle

FIELDS = (
    "f1",
    "hit",
    "em",
    "polarity",
    "blank",
    "length",
    "words",
    "pieces",
    "markers",
    "partial",
    "broken",
    "answer",
)


def grade(case, mark, spans, ref, guard):
    hit, f1, replies = compute(case, mark, spans, ref)
    ref = tokens(ref)
    rows = []
    aliases = {}
    for h, views in enumerate(case.graph.levels):
        for j, runs in enumerate(views):
            flags = guard.inspect(runs)
            check(flags["broken"] == 0 and flags["words"] <= WIDTHS[h])
            v = case.reply[h][j]
            y = replies[h][j]
            check(y == tuple(tokens(v)))
            polarity = int(any(marker(t) for t in v.split()))
            rows.append(
                (
                    f1[h][j],
                    hit[h][j],
                    int(bool(y) and ref == list(y)),
                    polarity,
                    int(not y),
                    len(y),
                    flags["words"],
                    len(case.source[h][j]),
                    flags["markers"],
                    flags["partial"],
                    flags["broken"],
                    aliases.setdefault(y, len(aliases)),
                )
            )
    return np.array(rows, "d")


def previous():
    check_seals("FREESIA-GRADED", "FREESIA-GRADE-CODE")
    with np.load(OUT) as z:
        names = z["names"].tolist()
        check(z["metrics"].tolist() == list(METRICS))
        cols = [names.index(k) for k in REGISTERED]
        return z["books"], z["views"][:, cols]


def audit(old, data, layout):
    evidence = data[layout.locations].sum(0)
    tested = 0
    for j, k in enumerate(FIELDS):
        name = "support" if k == "hit" else k
        if name in METRICS:
            check(
                np.allclose(
                    evidence[..., j], old[..., METRICS.index(name)], rtol=0.0, atol=1.0e-10
                ),
                name,
            )
            tested += 1
    check(tested == 8)


def run(split):
    check(split in SPLITS)
    check_seals(
        "POPPY-FIT-PLAN",
        "POPPY-TARGET-CODE",
        "PEONY-CHECK-CODE",
        "GUTEN-MATCH",
        "CAMELLIA-CODE",
        "AZALEA-SCOPE-CODE",
    )
    if split == "test":
        check_seals("POPPY-SELECTED", "POPPY-COMMITTED", "POPPY-DECISION-CODE")
        ids, earlier = previous()
    seq = inventory(split)
    refs = answer_data(catalog(split))
    truth = labels(split)
    ledger = []
    initial = clock()
    for j, ((m, source, cases, _, _, _), r) in enumerate(zip(bundle(split), seq, strict=True)):
        check(r["book"] == m["book"] and source["sha"] == r["source"] and r["input"] == m["input"])
        book = int(r["book"])
        a, names, _, _ = graph(r, False)
        check(names == REGISTERED)
        shelf, marks, task = targets(m, truth)
        guard = Guard.from_shelf(shelf)
        answers = sorted(refs[book])
        check([q for q, v in answers] == [key(c.question) for c in cases])
        pieces = []
        for i, (case, mark, span, (_, ref)) in enumerate(
            zip(cases, marks, task.spans, answers, strict=True)
        ):
            check(
                np.array_equal(a.index[i], case.graph.index)
                and np.array_equal(a.sizes[i], case.graph.widths)
            )
            pieces.append(grade(case, mark, span, ref, guard))
        y = np.vstack(pieces)
        check(y.shape == (a.ptr[-1], len(FIELDS)) and np.isfinite(y).all())
        if split == "test":
            check(ids[j] == book)
            audit(earlier[j], y, a)
        f = address(book, "targets")
        sha = save(f, dict(fields=np.array(FIELDS), y=y))
        ledger.append(
            dict(
                book=book,
                split=split,
                features=r["sha"],
                nodes=len(y),
                questions=PER,
                checked=int(split == "test"),
                bytes=f.stat().st_size,
                sha=sha,
            )
        )
        print(split, j + 1, book, len(y), round(clock() - initial, 2), flush=True)
    write("poppy_" + split + "_targets", ledger)
    print("verified", split, len(ledger), sum(r["nodes"] for r in ledger))


if __name__ == "__main__":
    run(sys.argv[1])
