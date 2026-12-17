"""Replay the comparison and all confidence limits from public numeric records."""

import sys
from collections import defaultdict

import numpy as np

from src.azalea_compare import compare, rivals, weights
from src.azalea_display import MENUS, SOLVERS, policy_names
from src.azalea_grade import META, groups, select
from src.data import OUT
from src.guten import WIDTHS, check
from src.guten_windows import QUANTUM
from src.velocity_store import check_seals

from .common import write
from .rooted_data import tab


def historic(books):
    check_seals(
        "GUTEN-TEST-VIEWS",
        "GUTEN-TEST-GRADES",
        "BIND-REPORT",
        "DEFER-REPORT",
        "CEDAR-LIVE-REPORT",
        "GUTEN-INSPECTION-REPORT",
    )
    all_methods = []
    rows = []
    with np.load(OUT / "guten-test-views.npz") as x, np.load(OUT / "guten-test-hits.npz") as t:
        ids = x["books"]
        menu = ["guten." + str(k) for k in x["methods"]]
        counts = t["hits"].sum(axis=1)
    check(counts.shape == (60, 187, 3) and np.array_equal(ids, books))
    all_methods.extend(menu)
    rows.extend(
        (b, s, z) for b, v in zip(ids, counts, strict=True) for s, z in zip(menu, v, strict=True)
    )
    for k, n in (
        ("bind_books", 24),
        ("guten_test_ins_books", 87),
        ("defer_books", 36),
        ("cedar_live_grades", 30),
    ):
        observed = []
        for r in tab(k):
            prefix = k + "." + (r["fee"] + "." if k == "bind_books" else "")
            name = prefix + r["method"]
            keys = ("at48", "at112", "at224") if k == "bind_books" else META
            code = [int(r[j]) for j in keys]
            check(sum(code) == int(r["hits"]))
            rows.append((int(r["book"]), name, code))
            if name not in observed:
                observed.append(name)
        check(len(observed) == n)
        all_methods.extend(observed)
    data = rivals(books, all_methods, rows)
    check(data.shape == (60, 364, 3))
    return all_methods, data


def restored(split, policies):
    bound = tab("azalea_" + split + "_bounds")
    books = np.array([int(t["book"]) for t in bound])
    check(len(books) == (16 if split == "val" else 60))
    rows = tab("azalea_" + split + "_results")
    data = rivals(
        books, policies, [(int(t["book"]), t["method"], [int(t[k]) for k in META]) for t in rows]
    )
    check(all(sum(int(t[k]) for k in META) == int(t["hits"]) for t in rows))
    check(all(int(t["lost"]) == 0 or t["method"].endswith("__independent") for t in rows))
    return books, data


def verified_selection():
    check_seals("AZALEA-SELECTED", "AZALEA-GRADE-CODE", "AZALEA-DECISION", "AZALEA-REPORT-CODE")
    _, y = restored("val", MENUS)
    c = select(y.sum(0))
    check([{k: str(v) for k, v in c.items()}] == tab("azalea_choice"))
    return c


def scores(split, policies, data):
    displays = defaultdict(list)
    for t in tab("azalea_" + split + "_grades"):
        displays[t["method"], int(t["width"])].append(t)
    old = defaultdict(list)
    for t in tab("azalea_" + split + "_results"):
        old[t["method"]].append(t)
    rows = []
    for j, key in enumerate(policies):
        for h, width in enumerate(WIDTHS):
            v = displays[key, width]

            def amount(k, v=v):
                return sum(int(z[k]) for z in v)

            n = amount("n")
            good = amount("hit")
            check(n == 30 * len(data) and good == data[:, j, h].sum())
            check(amount("broken") == 0 or key == "unprotected")
            check(all(0 <= int(x["words"]) <= width * int(x["n"]) for x in v))
            rows.append(
                dict(
                    split=split,
                    method=key,
                    width=width,
                    n=n,
                    hits=good,
                    pct=100 * good / n,
                    words=amount("words") / n,
                    pieces=amount("pieces") / n,
                    markers=amount("markers"),
                    guarded=amount("guarded"),
                    broken=amount("broken"),
                    partial=amount("partial"),
                    empty=amount("empty"),
                    placed=amount("placed"),
                    predicted=amount("predicted") / QUANTUM / n,
                    all_lost=sum(int(z["lost"]) for z in old[key]),
                    all_cases=sum(int(z["cases"]) for z in old[key]),
                )
            )
    return rows


def certificates(split):
    groups = defaultdict(list)
    for r in tab("azalea_" + split + "_proof"):
        groups[r["estimate"]].append(r)
    rows = []
    for k, v in groups.items():

        def count(name, v=v):
            return sum(int(a[name]) for a in v)

        n = count("n")
        rows.append(
            dict(
                split=split,
                estimate=k,
                n=n,
                certified=count("settled"),
                improved=count("improved"),
                conflicts=count("incompatible"),
                branches=count("expanded"),
                calls=count("calls"),
                states=count("states"),
                top=count("independent") / (3 * n * QUANTUM),
                greedy=count("greedy") / (3 * n * QUANTUM),
                score=count("lower") / (3 * n * QUANTUM),
                remaining=(count("upper") - count("lower")) / (3 * n * QUANTUM),
                max_gap=max(int(t["maxgap"]) for t in v) / (3 * QUANTUM),
            )
        )
    return rows


def comparisons(books, names, data, choice):
    check(len(books) == 60)
    older, archive = historic(books)
    idx = groups(names)
    policy = choice["policy"]
    current = names.index(policy)
    own = data[:, current]
    p = names.index(choice["rival"])
    a = names.index(policy.replace("joint_", "direct_"))
    matched = policy.split("__")[0]
    direct = [i for i in range(len(names)) if idx["direct"][i]]
    other = [i for i in range(len(names)) if idx["additional"][i]]
    cohorts = {}
    for k, methods, past in (
        ("direct", direct, False),
        ("archive", [], True),
        ("pooled", direct, True),
        ("strong", direct + other, True),
        ("same_information", other, False),
        ("matched", [a], False),
        ("selected_direct", [p], False),
        ("earlier_protected", [names.index("prior__coupled")], False),
        ("whole_sentence", [names.index("sentences")], False),
        ("unprotected", [names.index("unprotected")], False),
        *((t, [names.index(matched + "__" + t)], False) for t in SOLVERS if t != "coupled"),
    ):
        labels = [names[i] for i in methods]
        subset = data[:, methods]
        if past:
            subset = np.concatenate([subset, archive], axis=1)
            labels.extend(older)
        cohorts[k] = (labels, subset)
    w = weights(len(books))
    out = []
    for k, (labels, v) in cohorts.items():
        out += compare(w, k, policy, own, labels, v)
    for _k, tag in (
        ("selected_direct", choice["rival"]),
        ("sentences", "sentences"),
        ("unprotected", "unprotected"),
    ):
        out += compare(w, "archive", tag, data[:, names.index(tag)], older, archive)
    return out


def main(mode):
    choice = verified_selection()
    check_seals("AZALEA-GRADED")
    names = policy_names(choice["policy"])
    books, data = restored("test", names)
    _, validation = restored("val", MENUS)
    rows = scores("val", MENUS, validation) + scores("test", names, data)
    paths = certificates("val") + certificates("test")
    paired = comparisons(books, names, data, choice)
    check(mode in ("export", "verify"))
    for name, v in (("scores", rows), ("certificates", paths), ("paired", paired)):
        label = "azalea_" + name
        if mode == "export":
            write(label, v)
        actual = tab(label)
        for t, r in zip(actual, v, strict=True):
            check(t.keys() == r.keys())
            for k, expected in r.items():
                if str(expected) != t[k]:
                    check(
                        isinstance(expected, (float, np.floating))
                        and np.isclose(float(t[k]), expected, rtol=1e-10, atol=1e-10)
                    )
    print(mode, "verified", len(rows), len(paths), len(paired), choice["policy"])


if __name__ == "__main__":
    main(sys.argv[1])
