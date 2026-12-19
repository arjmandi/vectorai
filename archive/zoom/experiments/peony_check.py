"""Compute independently reproducible ceilings from the released menu and the same answers."""

import sys
from collections import Counter
from time import perf_counter as clock

import numpy as np

from src.data import key
from src.freesia_book import PRIMARY
from src.guten import WIDTHS, check
from src.peony_grade import sealed, widths
from src.velocity_store import check_seals

from .camellia_check import answer_data
from .common import tokens, write
from .freesia_grade import OUT
from .guten_data import catalog
from .guten_enroll import targets
from .guten_marks import labels
from .peony_source import books
from .rooted_data import tab


def compute(case, mark, spans, ref):
    hit = []
    score = []
    answers = case.answers()
    gold = Counter(tokens(ref))
    n = sum(gold.values())
    for h, nodes in enumerate(case.graph.levels):
        x = []
        y = []
        for j, runs in enumerate(nodes):
            literal = bool(mark.target and any(mark.target in v.lower() for v in case.source[h][j]))
            check(literal == any(a <= s < t <= b for a, b in runs for s, t, _ in spans))
            reply = answers[h][j]
            common = sum((Counter(reply) & gold).values())
            x.append(int(literal))
            y.append(2 * common / (len(reply) + n) if common else 0.0)
        hit.append(np.array(x))
        score.append(np.array(y))
    return tuple(hit), tuple(score), answers


def aggregate(book, rows):
    check(len(rows) == 30 and all(tuple(r) == tuple(rows[0]) for r in rows))
    return dict(book=book, **{k: sum(r[k] for r in rows) for k in rows[0]})


def run(action):
    check(action in ("export", "verify"))
    check_seals(
        "PEONY-PLAN",
        "PEONY-CHECK-CODE",
        "FREESIA-GRADED",
        "FREESIA-GRADE-CODE",
        "GUTEN-MATCH",
        "CAMELLIA-CODE",
        "FREESIA-RECORD",
    )
    with np.load(OUT) as z:
        ids = z["books"]
        keys = z["names"].tolist()
        ms = z["metrics"].tolist()
        old = z["views"][..., [ms.index("support"), ms.index("f1")]]
    check(old.shape == (60, 226, 3, 2))
    truth = answer_data(catalog("test"))
    gold = labels("test")
    path_out = []
    screen_out = []
    first = clock()
    for j, (m, names, items) in enumerate(books()):
        book = ids[j]
        check(int(m["book"]) == book)
        _, marks, task = targets(m, gold)
        refs = sorted(truth[book])
        check([q for q, v in refs] == [key(c.question) for c in items])
        paths = []
        displays = [[] for _ in WIDTHS]
        seen = np.zeros((len(names), 3, 2))
        for case, mark, span, (_, ref) in zip(items, marks, task.spans, refs, strict=True):
            hit, f1, answers = compute(case, mark, span, ref)
            g, p = case.graph, case.primary
            check(np.array_equal(g.index[names.index(PRIMARY)], p))
            for h, (x, y) in enumerate(zip(hit, f1, strict=True)):
                seen[:, h] += np.column_stack([x, y])[g.index[:, h]]
            paths.append(sealed(g, hit, f1, p))
            for rows, r in zip(displays, widths(g, hit, f1, answers, p), strict=True):
                rows.append(r)
        check(np.allclose(seen, old[j, [keys.index(k) for k in names]], rtol=0.0, atol=1e-10))
        path_out.append(aggregate(book, paths))
        for w, collection in zip(WIDTHS, displays, strict=True):
            screen_out.append(dict(width=w, **aggregate(book, collection)))
        print(j + 1, book, len(paths), round(clock() - first, 2), flush=True)
    check(len(path_out) == 60 and len(screen_out) == 180)
    for k, out in (("paths", path_out), ("levels", screen_out)):
        target = "peony_" + k
        if action == "export":
            write(target, out)
        check(tab(target) == [{k: str(v) for k, v in x.items()} for x in out])
    print("verified", action, len(path_out), len(screen_out))


if __name__ == "__main__":
    run(sys.argv[1])
