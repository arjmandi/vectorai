"""Grade ability to insert missing evidence on previously committed test views."""

import csv
import sys
from collections import Counter, defaultdict

import numpy as np

from src.azalea import shortlist
from src.azalea_compare import weights
from src.azalea_display import decode, policy_names
from src.azalea_scope import Guard
from src.camellia import CONTRAST, CUTS, REASONS, opportunity, overlap, parts, synthetic, tokens
from src.data import RESULTS, key
from src.guten import WIDTHS
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .azalea_display import restore, selection
from .azalea_predict import fetch
from .common import write
from .fable_data import RAW
from .guten_capture import load
from .guten_data import HASHES, catalog, inputs, require
from .guten_enroll import targets
from .guten_marks import labels
from .rooted_data import tab

DRIVER = "camellia_"
SHORT = ("selected", "matched", "older", "plain", "sentences", "free")


def outputs(mode, name, rows):
    tag = DRIVER + name
    if mode == "export":
        write(tag, rows)
    with (RESULTS / (tag + ".csv")).open(newline="") as f:
        lines = list(csv.DictReader(f))
    require([{k: str(v) for k, v in row.items()} for row in rows] == lines, tag)


def answer_data(seq):
    import pyarrow.parquet as pq

    address = RAW / "questions.parquet"
    require(digest(address) == HASHES["questions"])
    ids = [int(m["book"]) for m in seq]
    rows = pq.read_table(
        address,
        columns=["Book ID", "Question", "Answer"],
        filters=[("Book ID", "in", ids)],
        use_threads=False,
    ).to_pylist()
    bank = defaultdict(list)
    for r in rows:
        bank[r["Book ID"]].append((key(r["Question"]), r["Answer"]))
    require(set(bank) == set(ids) and all(len(v) == 30 for v in bank.values()))
    return bank


def validate_evidence(m, views, est, labs, answers, selected):
    book = int(m["book"])
    ref = sorted(answers[book])
    require([a for a, _ in ref] == [key(q) for q in inputs(m).questions])
    shelf, marks, task = targets(m, labs)
    guard = Guard.from_shelf(shelf)
    source = tokens(" ".join(shelf.chunks))
    lower = [x.lower() for x in shelf.chunks]
    contrast = np.logical_or.reduceat(
        np.asarray([bool(tokens(w).keys() & CONTRAST) for c in lower for w in c.split()]),
        guard.bounds[:-1],
    )
    d = load(m)[1]
    direct = shortlist(d)
    require(selected == "joint_exact_100_50__coupled")
    methods = (
        selected,
        selected.replace("joint_", "direct_"),
        "prior__coupled",
        "unprotected",
        "sentences",
        selected.replace("__coupled", "__independent"),
    )
    methods = dict(zip(methods, SHORT, strict=True))
    lookup = defaultdict(Counter)
    causes = defaultdict(Counter)
    for i, _, name, path in decode(views, policy_names(selected)):
        if name not in methods:
            continue
        rel = methods[name]
        ref_text = ref[i][1]
        present = int(bool(ref_text.strip()) and any(ref_text.lower() in chunk for chunk in lower))
        regions = [
            list(zip(d["left"][i, j], d["right"][i, j], strict=True))
            for j in (
                np.arange(32),
                direct[i],
                np.union1d(est["joint_ids"][i], est["prior_ids"][i]),
            )
        ]
        for j, runs in enumerate(path):
            ev = parts(guard, runs, contrast)
            lex = overlap(shelf, runs, ref_text, source)
            require(lex["complete"] <= present and (ev["broken"] == 0 or rel == "plain"))
            support = int(any(x <= a and b <= y for a, b, _ in task.spans[i] for x, y in runs))
            q = lookup[(rel, WIDTHS[j])]
            q.update(dict(n=1, support=support, extractable=present, **lex, **ev))
            if rel == "selected":
                r = opportunity(guard, task.spans[i], path, j, regions)
                require(r["hit"] == support)
                causes[WIDTHS[j]].update(r)
    why = []
    grades = []
    for width, row in causes.items():
        require(sum(row[k] for k in REASONS) == 30 and sum(row[k] for k in CUTS) == row["miss"])
        require(row["disjoint"] + row["partial"] == row["miss"] and row["append"] <= row["keep"])
        require(width != 48 or row["miss"] == row["keep"])
        why.append(dict(book=book, width=width, n=30, **row))
    for (rel, w), r in lookup.items():
        require(r["n"] == 30)
        grades.append(dict(book=book, width=w, view=rel, **r))
    return why, grades


def paired(rows):
    a = weights(60, seed=143265)
    out = []
    for width in WIDTHS:
        v = {k: [r for r in rows if r["view"] == k and int(r["width"]) == width] for k in SHORT}
        require(all(len(s) == 60 and len(set(int(r["book"]) for r in s)) == 60 for s in v.values()))
        for k in SHORT[1:]:
            require([r["book"] for r in v[k]] == [r["book"] for r in v["selected"]])
            for metric in ("support", "complete", "recall", "all_tokens", "affected"):
                x, y = [np.asarray([float(r[metric]) for r in v[t]]) for t in ("selected", k)]
                d = a @ (x - y) * (100 / 1800)
                lo, hi = np.quantile(d[1:], [0.025, 0.975])
                out.append(
                    dict(
                        width=width,
                        alternative=k,
                        metric=metric,
                        n=1800,
                        selected=100 * x.sum() / 1800,
                        rival=100 * y.sum() / 1800,
                        delta=d[0],
                        lo=lo,
                        hi=hi,
                        draws=10000,
                        seed=143265,
                    )
                )
    return out


def main(mode):
    require(mode in ("export", "verify", "public"))
    check_seals("CAMELLIA-PLAN", "AZALEA-GRADED", "AZALEA-SELECTED", "CAMELLIA-CODE")
    outputs(mode, "examples", list(synthetic()))
    if mode == "public":
        check_seals("CAMELLIA-GRADES")
        reasons = tab("camellia_misses")
        grades = tab("camellia_books")
    else:
        check_seals("AZALEA-TEST-SPANS", "AZALEA-TEST-DISPLAYS")
        selected = selection("test")
        seq = catalog("test")
        labels_test = labels("test")
        ref = answer_data(seq)
        reasons = []
        grades = []
        for i, (m, r, a) in enumerate(
            zip(seq, tab("azalea_test_displays"), tab("azalea_test_spans"), strict=True)
        ):
            x, y = validate_evidence(m, restore(m, r), fetch(m, a), labels_test, ref, selected)
            reasons.extend(x)
            grades.extend(y)
            print(i + 1, len(reasons), len(grades), flush=True)
        outputs(mode, "misses", reasons)
        outputs(mode, "books", grades)
    require(len(reasons) == 180 and len(grades) == 1080)
    for width in WIDTHS:
        prefix = [x for x in reasons if int(x["width"]) == width]
        group = [x for x in grades if int(x["width"]) == width and x["view"] == "selected"]
        require([int(r["hit"]) for r in prefix] == [int(r["support"]) for r in group])
        truth = [
            x
            for x in tab("azalea_test_grades")
            if x["method"] == "joint_exact_100_50__coupled" and int(x["width"]) == width
        ]
        require(
            [(int(r["book"]), int(r["hit"])) for r in prefix]
            == [(int(r["book"]), int(r["hit"])) for r in truth]
        )
    outputs(mode, "contrasts", paired(grades))
    print(mode, "verified", len(reasons), len(grades))


if __name__ == "__main__":
    main(sys.argv[1])
