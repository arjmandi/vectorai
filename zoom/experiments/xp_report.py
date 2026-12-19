"""Public paired analysis from cluster totals alone, including comparators with more access."""

import csv
import sys

import numpy as np

from src.guten import WIDTHS
from src.scope_pair import OUT, check, lock
from src.xp_budget import NATIVE, labels
from src.xp_data import SIZES, emit, read
from src.xp_eval import BOOK, LEXICAL, OUTCOMES, RAW, WORK, methods
from src.xp_stats import contrast, draw, validate_choices, weights

from .xp_grade import choose, data

PRIMARY = "aligned_transport_sentences_all__coupled"
WIDE = "certified_1024__coupled"
BUDGET = ("48", "112", "224")
ROLES = ("gradient", "pooling")
PREVIOUS = (
    "MIMOSA-VAL-GRADED",
    "MIMOSA-TEST-GRADED",
    "ACACIA-TEST-GRADED",
    "LANTANA-CHOSEN",
    "LANTANA-GRADED",
    "LOBELIA-GRADED",
    "CONDA-FOUR-PANELS",
)


def table(tag):
    with (OUT / (tag + ".csv")).open() as f:
        return list(csv.DictReader(f))


def choices(task):
    picked = [r for r in read("selection") if r["task"] == task]
    indices = [int(r["index"]) for r in picked]
    pool = validate_choices(task, indices)
    for r, i in zip(picked, indices, strict=True):
        check(labels(task == "books")[i] == r["policy"])
    return indices, pool


def history_books(books):
    (r,) = table("mimosa_decision")
    check(r["policy"] == PRIMARY)
    with np.load(OUT / "mimosa_test_books.npz", allow_pickle=False) as m:
        names = m["names"].tolist()
        values = m["totals"][..., 0]
        check(np.array_equal(books, m["books"]) and len(names) == 480)
    with np.load(OUT / "acacia_test_books.npz", allow_pickle=False) as s:
        acacia = s["methods"].tolist()
        alt = s["hit"].sum(1)
        check(np.array_equal(books, s["books"]) and len(acacia) == 93)
    pools = {}
    for tag in ("sentences", "guards"):
        members = [
            n
            for n in names
            if "_transport_" not in n
            and not n.endswith("__independent")
            and (tag == "guards" or "_sentences_" in n)
        ]
        pools[tag] = members
    pools["other_sources"] = [name for name in acacia[:42] if not name.endswith("__independent")]
    check([len(v) for v in pools.values()] == [168, 336, 28])
    named = [PRIMARY, r["alternative"], r["direct"], WIDE]
    chosen = list(dict.fromkeys(named + pools["guards"] + pools["other_sources"]))
    m = {k: values[:, j] for j, k in enumerate(names)}
    check(not set(names) & set(acacia))
    m.update({k: alt[:, j] for j, k in enumerate(acacia)})
    counts = np.stack([m[k] for k in chosen], axis=1)
    check(
        counts[:, :4].sum(0).tolist()
        == [[700, 1105, 1271], [735, 1109, 1269], [730, 1107, 1270], [787, 1137, 1298]]
    )
    return chosen, counts, named, pools


def history_scope(x):
    choice = {r["group"]: int(r["index"]) for r in table("lantana_choice")}
    ids = [choice["many_energy"], choice["direct"]]
    j = methods(False).index(LEXICAL)
    with np.load(OUT / "lantana_passages.npz", allow_pickle=False) as y:
        for key in ("count", "open", "pop"):
            check(np.array_equal(y[key], x[key]))
        main = y["values"].take(ids, axis=2)[:, 1:, :]
        subset = y["focus"].tolist()
        check(subset == sorted(set(choice.values())))
        p = y["pairs"].take([subset.index(k) for k in ids], axis=2)[:, 1:, :, 0]
        through = y["all_three"].take(ids, axis=1)
    with np.load(OUT / "conda_four_passages.npz", allow_pickle=False) as q:
        names = q["names"].tolist()
        need = ids + [names.index("lobelia_grouped")]
        y = q["values"].take(need, axis=2)
        check(np.array_equal(q["count"], x["denom"][:, [2, 1, 3, 4, 5]]))
        check(np.array_equal(y[:, :, -1], x["metrics"][:, j][:, :, [2, 1, 3, 4, 5]]))
    check(np.array_equal(y[:, :, :2, :2], main[:, :, :, [0, 3]]))
    mix = np.concatenate((main[:, :, :, [2, 3, 0]], y[:, :, :2, 2:], p), axis=-1).transpose(
        0, 2, 1, 3
    )
    check(mix.sum(0)[:, :, 0].tolist() == [[665, 770, 777], [646, 778, 788]])
    check(mix.sum(0)[:, :, 1].tolist() == [[401, 475, 482], [385, 488, 496]])
    return [names[k] for k in ids], mix, through.sum(0)


def tag(book, i, picks):
    if i == picks[0]:
        return "selected_nested"
    if i == picks[1]:
        return "selected_independent"
    if i >= len(methods(book)) - 2:
        return "native_closed"
    if not book and methods(False)[i] == LEXICAL:
        return "lexical"
    if methods(book)[i].endswith(("__size", "__count")):
        return "control"
    return "adapter"


def native(task, split, x):
    n = SIZES[task + "_" + split]
    rows = []
    for i, name in enumerate(NATIVE):
        values = dict(zip(RAW, map(int, x["raw"][i]), strict=True))
        units = dict(zip(("with_" + k for k in RAW), map(int, x["affected"][i]), strict=True))
        rows.append(dict(task=task, split=split, n=n, policy=name, **values, **units))
    return rows


def review(task, dev, test, picks):
    book = task == "books"
    rows = []
    for i, policy in enumerate(labels(book)):
        d = dev["metrics"].sum(0)[i, :, 0]
        a = test["metrics"].sum(0)[i, :, 0]
        rows.append(
            dict(
                task=task,
                policy=policy,
                role=tag(book, i, picks),
                **{f"dev_{w}": int(v) for w, v in zip(WIDTHS, d, strict=True)},
                **{f"test_{w}": int(v) for w, v in zip(WIDTHS, a, strict=True)},
                dev_min=int(d.min()),
                test_min=int(a.min()),
                dev_sum=int(d.sum()),
                test_sum=int(a.sum()),
            )
        )
    return rows


def prices(x, picks, book):
    rows = []
    totals = x["metrics"].sum(0)
    for i, policy in enumerate(methods(book)):
        role = tag(book, i, picks)
        for t, width in enumerate(("free",) if role == "native_closed" else BUDGET):
            q = dict(zip(BOOK if book else OUTCOMES, map(int, totals[i, t]), strict=True))
            if not book:
                q.update(dict(zip(WORK, map(int, x["work"][i, t]), strict=True)))
                q.update(
                    through=int(x["all_three"][:, i, 1].sum()),
                    through_quartet=int(x["all_three"][:, i, 2].sum()),
                    blank_correct=int(x["blank_correct"][i, t]),
                    blank_groups=int(x["groups_with_blank"][i, t]),
                    blank_win=int(x["blank_win"][i, t]),
                    groups_lost=int(x["groups_lost"][i, t - 1]) if t else 0,
                    groups_gained=int(x["groups_gained"][i, t - 1]) if t else 0,
                    item_losses=int(x["moves"][t + 1, i, 4]) if t else 0,
                    item_gain=int(x["moves"][t + 1, i, 5]) if t else 0,
                    required_unknown=int(x["pairs"][:, t + 1, i, 1, 0].sum()),
                    required_binary=int(x["pairs"][:, t + 1, i, 2, 0].sum()),
                    issued_unknown=int(x["moves"][t + 1, i, 2]),
                )
            rows.append(dict(policy=policy, role=role, width=width, **q))
    return rows


def requests(task, metric, x, picks, pool):
    book = task == "books"
    n = len(labels(book))
    values = x["metrics"][:, :n, :, metric]
    check(values.shape[2] == 3)
    names = list(labels(book))

    def admit(name, amount):
        nonlocal values
        check(name not in names)
        names.append(name)
        values = np.concatenate((values, amount[:, None, :]), axis=1)

    studies = []

    def add(reference, key, rivals):
        ids = [names.index(i) if isinstance(i, str) else i for i in rivals]
        studies.append((names.index(reference), key, ids, "single"))
        if len(ids) > 1:
            studies.append((names.index(reference), key, ids, "level"))

    selected = names[picks[0]]
    if book:
        extra, other, named, groups = history_books(x["books"])
        values = np.concatenate((values, other), axis=1)
        names.extend(extra)
        primary = PRIMARY
        for key in ("sentences", "guards", "other_sources"):
            add(selected, "selected_vs_" + key, groups[key])
        add(primary, "local_vs_direct_sentences", groups["sentences"])
        add(WIDE, "local_vs_different_sources", groups["other_sources"])
        for k, r in zip(("guarded", "independent_local", "broader"), named[1:], strict=True):
            add(r, k + "_vs_selected", [picks[0]])
            add(r, k + "_vs_external", pool["nested"])
    else:
        primary = LEXICAL
        admit(LEXICAL, x["metrics"][:, methods(False).index(LEXICAL), :, metric])
        if metric < 9:
            extra, other, _ = history_scope(x)
            for i, k in enumerate(ROLES):
                admit(extra[i], other[:, i, :, metric])
                add(extra[i], k + "_vs_selected", [picks[0]])
                add(extra[i], k + "_vs_external", pool["nested"])
    add(primary, "primary" if metric == 0 else "companion", [picks[0]])
    add(primary, "vs_chosen_independent", [picks[1]])
    add(primary, "vs_nested", pool["nested"])
    add(primary, "vs_independent", pool["independent"])
    add(primary, "vs_controls", pool["controls"])
    add(selected, "external_vs_controls", pool["controls"])
    add(selected, "external_vs_independent", [picks[1]])
    check(len(set(names)) == len(names))
    return names, values, studies


def compare(task, x, picks, pool):
    book = task == "books"
    w = weights(task, len(x["denom"]))
    out = []
    for metric in (0,) if book else (0, 1, 2, 3, 4, 5, 6, 7, 8, 12):
        names, totals, panels = requests(task, metric, x, picks, pool)
        obs, den = draw(w, totals, x["denom"][:, metric])
        for reference, key, ids, kind in panels:
            out.extend(
                contrast(
                    obs, den, names, reference, ids, kind, task, x["metric_names"][metric], key
                )
            )
    return out


def report(mode):
    check(mode in ("export", "verify", "replay"))
    lock(*PREVIOUS, "XPROVENCE-ANALYSIS-PLAN", "XPROVENCE-SELECTION", "XPROVENCE-REPORT-CODE")
    if mode != "export":
        lock("XPROVENCE-RESULTS")
    choose(mode)
    summary, all_native, paired = [], [], []
    for task in ("books", "scope"):
        dev = data(task + "_dev")
        test = data(task + "_test")
        picks, menu = choices(task)
        summary.extend(review(task, dev, test, picks))
        all_native.extend(native(task, "dev", dev))
        all_native.extend(native(task, "test", test))
        rows = prices(test, picks, task == "books")
        emit(task, rows, mode)
        paired.extend(compare(task, test, picks, menu))
    emit("adapters", summary, mode)
    emit("native", all_native, mode)
    emit("contrasts", paired, mode)
    main = [r for r in paired if r["comparison"] == "primary"]
    check(len(main) == 8)
    for r in main:
        print(
            r["task"],
            r["width"],
            r["reference_hits"],
            r["other_hits"],
            r["n"],
            round(r["delta_pp"], 3),
            round(r["low8"], 3),
            round(r["high8"], 3),
            flush=True,
        )


if __name__ == "__main__":
    report(*sys.argv[1:])
