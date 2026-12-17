"""Replay the three display levels and prediction losses, including direct controls."""

import sys
from collections import defaultdict

import numpy as np

from src.azalea_compare import compare, rivals, weights
from src.azalea_display import SOLVERS
from src.azalea_grade import META
from src.gardenia_display import MENUS, policy_names
from src.gardenia_grade import groups, select
from src.guten import WIDTHS, check
from src.guten_windows import QUANTUM
from src.magnolia_display import policy_names as previous_names
from src.velocity_store import check_seals

from .common import write
from .magnolia_report import archive_for
from .magnolia_report import restored as previous
from .magnolia_report import verified_selection as earlier
from .rooted_data import tab


def restore(split, names):
    head = "gardenia_" + split + "_"
    books = [r["book"] for r in tab(head + "bounds")]
    check(len(books) == (60 if split == "test" else 16))
    rows = tab(head + "results")
    data = rivals(books, names, [(r["book"], r["method"], [int(r[k]) for k in META]) for r in rows])
    check(all(sum(int(r[k]) for k in META) == int(r["hits"]) for r in rows))
    check(all(int(r["lost"]) == 0 or r["method"].endswith("__independent") for r in rows))
    return np.array(books, "i"), data


def report(split, names, data):
    head = "gardenia_" + split + "_"
    displays = defaultdict(list)
    for r in tab(head + "grades"):
        displays[r["method"], int(r["width"])].append(r)
    views = defaultdict(list)
    for r in tab(head + "results"):
        views[r["method"]].append(r)

    def totals(rows, *keys):
        return {k: sum(int(r[k]) for r in rows) for k in keys}

    scores = []
    for j, key in enumerate(names):
        summary = totals(views[key], "lost", "cases")
        for t, width in enumerate(WIDTHS):
            z = totals(
                displays[key, width],
                "n",
                "hit",
                "words",
                "pieces",
                "markers",
                "guarded",
                "broken",
                "partial",
                "empty",
                "placed",
                "predicted",
            )
            n = z.pop("n")
            good = z.pop("hit")
            check(
                n == 30 * len(data) and good == data[:, j, t].sum() and 0 <= z["words"] <= width * n
            )
            check(z["broken"] == 0 or key == "unprotected")
            scores.append(
                dict(
                    split=split,
                    method=key,
                    width=width,
                    n=n,
                    hits=good,
                    pct=100 * good / n,
                    words=z.pop("words") / n,
                    pieces=z.pop("pieces") / n,
                    predicted=z.pop("predicted") / QUANTUM / n,
                    **z,
                    all_lost=summary["lost"],
                    all_cases=summary["cases"],
                )
            )
    all_proofs = defaultdict(list)
    for r in tab(head + "proof"):
        all_proofs[r["estimate"]].append(r)
    paths = []
    for key, v in all_proofs.items():
        z = totals(
            v,
            "n",
            "settled",
            "improved",
            "incompatible",
            "expanded",
            "calls",
            "states",
            "independent",
            "greedy",
            "lower",
            "upper",
        )
        q = z["n"] * 3 * QUANTUM
        paths.append(
            dict(
                split=split,
                estimate=key,
                n=z["n"],
                certified=z["settled"],
                improved=z["improved"],
                conflicts=z["incompatible"],
                branches=z["expanded"],
                calls=z["calls"],
                states=z["states"],
                top=z["independent"] / q,
                greedy=z["greedy"] / q,
                score=z["lower"] / q,
                remaining=(z["upper"] - z["lower"]) / q,
                max_gap=max(int(t["maxgap"]) for t in v) / (3 * QUANTUM),
            )
        )
    return scores, paths


def earlier_archive(books):
    check_seals("MAGNOLIA-GRADED", "MAGNOLIA-RESULTS")
    base = earlier()
    old = previous_names(base["policy"])
    ids, prior = previous("test", old)
    check(np.array_equal(ids, books))
    names, archive, first = archive_for(books)
    names = names + ["magnolia." + k for k in old]
    archive = np.concatenate([archive, prior], axis=1)
    check(len(set(names)) == 588 and archive.shape == (60, 588, 3))
    return (
        names,
        archive,
        {"azalea": "azalea." + first["policy"], "magnolia": "magnolia." + base["policy"]},
    )


def comparisons(books, names, data, choice):
    old, a, earlier = earlier_archive(books)
    ix = groups(names)
    subject = choice["policy"]
    current = names.index(subject)
    name = subject.split("__")[0]
    methods = {
        k: list(np.flatnonzero(ix[k]))
        for k in ("control", "ordered", "exact", "signed", "full", "ablation")
    }
    all_other = [i for i in range(len(MENUS)) if i != current]
    full = np.arange(len(old))
    eligible = np.array([i for i, k in enumerate(old) if not k.endswith(".unprotected")])
    proof = np.array([i for i in eligible if old[i].startswith(("azalea.", "magnolia."))])
    literal = [k for k in ("control", "ordered", "exact", "signed", "full", "ablation")]
    mask = subject.split("_")[1]
    direct = subject.replace("_" + mask + "_", "_direct_")
    raw = subject.replace("_" + mask + "_", "_signed_")
    cohorts = [(k, methods[k], []) for k in literal]
    cohorts.extend(
        [
            ("older", [], eligible),
            ("known_guard", methods["control"], proof),
            ("pooled", methods["control"], eligible),
            ("all_other", all_other, eligible),
            ("incl_unprotected", all_other + [names.index("unprotected")], full),
        ]
    )
    cohorts.extend(
        (k, [names.index(v)], [])
        for k, v in (
            ("same_direct", direct),
            ("same_signed", raw),
            ("choice_direct", choice["rival"]),
            ("choice_bare", choice["reduced"]),
            ("same_bare", subject.replace("full_", "bare_")),
            ("whole_sentence", "sentences"),
            ("unprotected", "unprotected"),
            *((s, name + "__" + s) for s in SOLVERS if s != "coupled"),
        )
    )
    cohorts.extend((k, [], [old.index(v)]) for k, v in earlier.items())
    w = weights(len(books))
    out = []
    for k, j, h in cohorts:
        family = [names[i] for i in j] + [old[i] for i in h]
        rival = np.concatenate([data[:, j], a[:, h]], axis=1)
        check(len(set(family)) == len(family) and subject not in family)
        out += compare(w, k, subject, data[:, current], family, rival)
    for label in (choice["rival"], choice["reduced"]):
        out += compare(
            w,
            "older",
            label,
            data[:, names.index(label)],
            [old[i] for i in eligible],
            a[:, eligible],
        )
    return out


def errors(split, books):
    groups = defaultdict(dict)
    for r in tab("gardenia_" + split + "_losses"):
        d = groups[r["mode"], r["forecast"]]
        check(int(r["book"]) not in d)
        d[int(r["book"])] = r
    p = weights(len(books))
    rows = []
    for (mode, k), d in groups.items():
        v = [d[int(j)] for j in books]

        def vec(key, v=v):
            return np.array([float(r[key]) for r in v])

        def count(key, vec=vec):
            return int(vec(key).sum())

        earlier = groups[mode, "direct"]
        a = np.array([float(earlier[int(j)]["utility"]) for j in books])
        b = vec("prior")
        n = p @ vec("questions")
        cost = p @ vec("probes")
        diffs = {}
        for tag, z, den in (
            ("vs_raw", vec("raw") - vec("utility"), cost),
            ("vs_direct", a - vec("utility"), cost),
            ("vs_point", b - vec("mass"), cost),
            ("delta_top", vec("top") - np.array([int(earlier[int(j)]["top"]) for j in books]), n),
        ):
            delta = (p @ z) / den
            lo, hi = np.quantile(delta[1:], [0.025, 0.975])
            diffs.update({tag: delta[0], tag + "_lo": lo, tag + "_hi": hi})
        rows.append(
            dict(
                split=split,
                mode=mode,
                forecast=k,
                questions=count("questions"),
                probes=count("probes"),
                coherent=count("coherent"),
                repeated=count("repeated"),
                available=count("available"),
                visible=count("visible"),
                minimal=count("minimal"),
                yes=count("yes"),
                top=count("top"),
                utility=vec("utility").sum() / cost[0],
                mass=vec("mass").sum() / cost[0],
                raw=vec("raw").sum() / cost[0],
                prior=vec("prior").sum() / cost[0],
                improved=count("decreased"),
                worse=count("worse"),
                negative=count("negative"),
                law=count("law"),
                gain=vec("gain").sum(),
                minimum_slack=vec("minimum_slack").min(),
                **diffs,
            )
        )
    return rows


def main(action):
    check_seals(
        "GARDENIA-SELECTED",
        "GARDENIA-GRADED",
        "GARDENIA-REPORT-CODE",
        "GARDENIA-DECISION-PLAN",
        "GARDENIA-GRADE-CODE",
        "GARDENIA-DISPLAY-CODE",
        "AZALEA-REPORT-CODE",
        "MAGNOLIA-REPORT-CODE",
    )
    ids, val = restore("val", MENUS)
    choice = select(val.sum(0))
    check(tab("gardenia_choice") == [{k: str(v) for k, v in choice.items()}])
    names = policy_names(choice["policy"])
    books, data = restore("test", names)
    sv, pv = report("val", MENUS, val)
    st, pt = report("test", names, data)
    paired = comparisons(books, names, data, choice)
    err = errors("val", ids) + errors("test", books)
    for tag, rows in (
        ("scores", sv + st),
        ("certificates", pv + pt),
        ("paired", paired),
        ("errors", err),
    ):
        name = "gardenia_" + tag
        if action == "export":
            write(name, rows)
        for actual, expected in zip(tab(name), rows, strict=True):
            check(actual.keys() == expected.keys())
            for k, v in expected.items():
                if str(v) != actual[k]:
                    check(
                        isinstance(v, (float, np.floating))
                        and np.isclose(float(actual[k]), v, rtol=1.0e-10, atol=1.0e-10)
                    )
    print("verified", action, choice["policy"], len(st), len(pt), len(paired), len(err))


if __name__ == "__main__":
    main(sys.argv[1])
