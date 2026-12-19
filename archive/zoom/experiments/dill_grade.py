"""Compare sealed highlights with answer words, quote addresses and earlier view totals."""

import csv
import sys
from time import perf_counter as clock

import numpy as np

from src.data import RESULTS, key
from src.dill import TAGS, Source
from src.dill_grade import CEILING, EXTRA, METRICS, MODES, VIEWS, one, verify
from src.guten import check
from src.poppy_evaluation import unpack
from src.poppy_store import graph, inventory, read
from src.tulip import digest, save
from src.velocity_store import check_seals

FILE = RESULTS / "dill_books.npz"


def reference():
    with np.load(RESULTS / "poppy_test_books.npz") as f:
        config, values, _ = unpack(f)
        choice = read("choice")
        k = [i for i, row in enumerate(config) if row.family == "old"] + [
            int(t["index"]) for t in choice
        ]
        names = f["policies"].tolist() + ["poppy_" + r["kind"] + "_" + r["goal"] for r in choice]
        seen = f["names"].tolist()
        check([seen[i] for i in k[-6:]] == [t["name"] for t in choice])
        ordered = np.array([config[j].mode == "nested" for j in k])
        return f["books"], seen, names, ordered, k, values[:, k][:, :, :, [6, 7, 1]]


def build():
    from .camellia_check import answer_data
    from .common import tokens
    from .dill_choose import path
    from .guten_data import catalog
    from .guten_enroll import targets
    from .guten_marks import labels
    from .poppy_inputs import bundle
    from .poppy_select import frozen

    books, seen, names, ordered, ids, existing = reference()
    refs = answer_data(catalog("test"))
    truth = labels("test")
    with (RESULTS / "dill_choices.csv").open() as f:
        manifest = list(csv.DictReader(f))
    items = zip(manifest, bundle("test"), inventory("test"), read("test_placements"), strict=True)
    scores = []
    bounds = []
    totals = []
    union = []
    summary = np.zeros((len(names), 3, len(MODES), len(METRICS)))
    change = np.zeros((len(names), 2, len(TAGS), len(EXTRA)))
    for j, (r, (m, _, cases, _, _, _), meta, info) in enumerate(items):
        t = clock()
        check(
            r["book"] == m["book"] == meta["book"]
            and books[j] == int(r["book"])
            and r["input"] == meta["sha"]
        )
        f = path(r["book"])
        check(digest(f) == r["sha"])
        layout, policies, _, _ = graph(meta, False)
        check(policies == tuple(names[:-6]))
        with np.load(f) as z:
            check(z["tags"].tolist() == list(TAGS) and np.array_equal(layout.index, z["index"]))
            loc = z["loc"]
        shelf, marks, task = targets(m, truth)
        src = Source.make(shelf, tokens)
        answers = sorted(refs[int(r["book"])])
        chosen = frozen(meta, info, seen)[:, ids]
        check(np.array_equal(chosen[:, :-6], layout.index))
        y = np.zeros_like(summary)
        mid = np.zeros((len(names), 3, len(CEILING)))
        high = np.zeros((3, len(CEILING)))
        use = np.zeros((len(names), 3, len(VIEWS)))
        for i, (case, (question, value), span) in enumerate(
            zip(cases, answers, task.spans, strict=True)
        ):
            check(key(case.question) == question)
            idx = chosen[i] + layout.start[i] - layout.start[i, 0]
            ix = layout.ptr[i * 3 : i * 3 + 4]
            core, oracle, peak, diff = one(
                src, case, tokens(case.question), tokens(value), span, loc[ix[0] : ix[-1]], idx
            )
            y += core[idx]
            change += diff
            mid += oracle[idx]
            high += peak
            lengths = np.asarray([len(v) for h in case.source for v in h])
            resp = np.concatenate(case.identity)
            check(len(lengths) == len(core) == len(resp))
            raw = core[:, -1]
            use[..., :3] += np.stack([raw[:, 4], lengths, raw[:, 3]], axis=-1)[idx]
            for h in range(3):
                use[:, h, 3] += (resp[idx[:, h, None]] != resp[idx[:, :h]]).all(1)
                use[:, h, 4] += resp[idx[:, h]] == resp[idx[:, 0]]
        check(np.array_equal(use[..., :3], existing[j]))
        summary += y
        scores.append(y[..., :2].copy())
        bounds.append(mid)
        union.append(high)
        totals.append(use)
        if (j + 1) % 5 == 0:
            print(j + 1, r["book"], round(clock() - t, 3), flush=True)
    data = dict(
        books=books,
        names=np.array(names),
        ordered=ordered,
        modes=np.array(MODES),
        metrics=np.array(METRICS),
        variables=np.array(VIEWS),
        columns=np.array(CEILING),
        extras=np.array(EXTRA),
        summary=summary,
        change=change,
        totals=np.stack(totals).astype("i4"),
        scores=np.stack(scores),
        union=np.stack(union),
        bound=np.stack(bounds),
    )
    verify(data)
    return data


def replay():
    check_seals(
        "DILL-PLAN",
        "DILL-CORE",
        "DILL-CHOOSE-CODE",
        "DILL-CHOICES",
        "DILL-GRADE-CODE",
        "POPPY-GRADED",
        "POPPY-SELECTED",
        "POPPY-GRADE-CODE",
    )
    books, _, names, ordered, _, existing = reference()
    with np.load(FILE) as f:
        t = dict(f)
    verify(t)
    check(np.array_equal(t["books"], books) and np.array_equal(t["ordered"], ordered))
    check(t["names"].tolist() == names and np.array_equal(t["totals"][..., :3], existing))
    return t


def main(action):
    check_seals(
        "DILL-PLAN",
        "DILL-CORE",
        "DILL-CHOOSE-CODE",
        "DILL-CHOICES",
        "DILL-GRADE-CODE",
        "POPPY-SELECTED",
        "POPPY-GRADED",
        "GUTEN-MATCH",
        "CAMELLIA-CODE",
        "POPPY-COMMITTED",
        "POPPY-SELECT-CODE",
    )
    check(action in ("export", "verify", "replay"))
    if action == "replay":
        check_seals("DILL-BOOKS")
    else:
        if action == "verify":
            check(FILE.exists())
        print(save(FILE, build()))
    t = replay()
    print(action, len(t["names"]), len(t["modes"]), FILE.stat().st_size)


if __name__ == "__main__":
    main(sys.argv[1])
