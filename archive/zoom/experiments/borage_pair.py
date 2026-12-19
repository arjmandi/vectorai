"""Join after release. Verify all source observations and all unpaired totals."""

import sys
from time import perf_counter as clock

import numpy as np

from src import borage, chervil_store
from src.borage_pair import DISPLAY, QA, group, report, unpack
from src.caraway import normalized
from src.caraway_labels import visible_gold
from src.chervil_field import METHODS, NULL, addresses
from src.chervil_labels import tags
from src.data import RESULTS
from src.fennel import NAMES
from src.fennel_labels import coverage
from src.guten import WIDTHS, check
from src.velocity_store import check_seals

from . import chervil_decide
from .anise_choose import from_paths
from .common import write
from .fennel_choose import accepted, from_saved, public


def response(e, issued, t):
    choices = addresses(e, issued)
    good = np.asarray([(long in t.long, short in t.short) for long, short in choices], bool)
    return np.stack([issued != NULL, good], 2)


def joined(part):
    a = accepted(chervil_decide.from_file(part), chervil_decide.thresholds())
    b = accepted(borage.from_file(part), borage.thresholds())
    views1 = from_saved(part)
    views2 = from_saved(part, "borage")
    paths = from_paths(part)
    started = clock()
    for j, (p, q, row) in enumerate(
        zip(chervil_store.requests(part), borage.requests(part), tags(part), strict=True)
    ):
        s, u, title, seen, t = row
        check(
            (p.shard, p.j, normalized(p.title))
            == (q.shard, q.j, normalized(q.title))
            == (s, u, title)
        )
        check(
            p.question == q.question
            and p.w == q.w
            and all(
                np.array_equal(getattr(p, k), getattr(q, k))
                for k in ("ids", "bits", "cs", "src", "prob")
            )
        )
        y = visible_gold(t, p.ids)[0]
        all_hits = []
        for z in (views1[j], views2[j], paths[j]):
            hit = np.zeros(z.shape[:2], bool)
            for v in y.values():
                hit |= coverage(z, v)
            all_hits.append(hit.ravel())
        scores = np.concatenate([response(p, a[j], t), response(q, b[j], t)])
        raw = np.concatenate(
            [[1, bool(t.long), bool(t.short), bool(t.text)], scores.ravel(), *all_hits]
        )
        yield title, seen, raw.astype("i1")
        if (j + 1) % 500 == 0:
            print(part, j + 1, round(clock() - started, 3), flush=True)


def audit(part, k, d):
    head, x, y = unpack(d[k].sum(0))
    n = int(head[0])
    reference = {}
    for prefix, name in (("base_", "chervil"), ("new_", "borage")):
        for r in public(f"{name}_{part}_qa_summary"):
            if r["part"] == k and r["mode"] == "selected":
                reference[prefix + r["name"], r["task"]] = r
    check(len(reference) == 4 * len(METHODS))
    for j, m in enumerate(QA):
        for i, task in enumerate(("long", "short")):
            r = reference[m, task]
            check(
                int(r["n"]) == n
                and int(r["gold"]) == head[i + 1]
                and np.array_equal(x[j, i], [int(r["issued"]), int(r["good"])])
            )
    visible = {}
    for prefix, name in (("base_", "fennel"), ("new_", "borage"), ("plan_", "anise")):
        for r in public(name + "_" + part + "_screens"):
            if r["part"] == k:
                check(int(r["n"]) == n and int(r["text_gold"]) == head[3])
                visible[prefix + r["policy" if name == "anise" else "name"], int(r["width"])] = int(
                    r["text"]
                )
    check(len(visible) == len(DISPLAY) * 3 and len(NAMES) * 2 < len(DISPLAY))
    for j, m in enumerate(DISPLAY):
        check(np.array_equal(y[j], [visible[m, w] for w in WIDTHS]))


def run(part, action):
    check(part in ("val", "eval") and action in ("export", "replay", "verify"))
    base = "BORAGE-" + part.upper()
    check_seals(
        "BORAGE-PAIR-PLAN",
        "BORAGE-PAIR-CODE",
        "BORAGE-GRADE-CODE",
        base + "-QA",
        base + "-DISPLAY",
        "BORAGE-VAL-DISPLAY",
        "ANISE-" + ("SELECTED" if part == "val" else "GRADED"),
        "CHERVIL-" + ("SELECTED" if part == "val" else "GRADED"),
        "FENNEL-" + ("SELECTED" if part == "val" else "GRADED"),
    )
    if action != "export":
        check_seals(base + "-PAIRED")
    f = RESULTS / ("borage_" + part + "_joint.npz")
    if action != "replay":
        known = group(joined(part), part, public("borage_selection")[0]["primary"])
        if action == "export":
            np.savez_compressed(f, **known)
    with np.load(f) as z:
        d = dict(z)
    if action != "replay":
        check(set(d) == set(known) and all(np.array_equal(v, known[k]) for k, v in d.items()))
    rows = []
    for k in (part,) if part == "val" else ("eval", "familiar", "other"):
        audit(part, k, d)
        rows += report(d, k)
        print(k, len(rows), flush=True)
    key = "borage_" + part + "_comparison"
    if action == "export":
        write(key, rows)
    check(public(key) == [{k: str(v) for k, v in row.items()} for row in rows])
    print("verified", part, action, len(rows))


if __name__ == "__main__":
    run(*sys.argv[1:])
