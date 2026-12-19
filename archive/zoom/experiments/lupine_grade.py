"""Freeze selective quotations, replay complete-title grades and reprice the direct controls."""

import sys

import numpy as np

from src.caraway_stats import group_ids
from src.chervil_labels import tags
from src.data import RESULTS
from src.guten import check
from src.lupine_answer import COLUMNS, INDEX, TAGS
from src.lupine_grade import FAMILY, MAIN, MODES, calibrate, fresh, grade, header
from src.lupine_stats import ABOUT, NAMES, pack, report, summary
from src.sumac_data import table
from src.tarragon_stats import PANELS
from src.tulip import save
from src.velocity_store import check_seals

from .common import write


def thresholds():
    check_seals("LUPINE-VAL-GRADED")
    z = table("lupine_thresholds")
    keys = [(s, t, c) for s in ("initial", "refined") for t in TAGS for c in COLUMNS]
    check([(r["fit"], r["method"], r["confidence"]) for r in z] == keys)
    return np.array([float(r["score"]) for r in z]).reshape(2, len(TAGS), len(COLUMNS))


def freeze(part, act):
    from .lupine_check import read as revised
    from .lupine_previous import read
    from .lupine_read import restore

    earlier = read(part)
    a = restore(part)
    b = revised(part)
    check(str(earlier["records"]) == str(a["records"]) == str(b["records"]))
    raw = []
    titles = []
    for i, (_, _, title, seen, t) in enumerate(tags(part)):
        check(np.array_equal(earlier["head"][i], header(t)) and earlier["flags"][i] == seen)
        raw.append([fresh(read, i, t) for read in (a, b)])
        titles.append(title)
    check(np.array_equal(earlier["groups"], group_ids(titles)))
    first, second = np.stack(raw, axis=1)
    if part == "val":
        total = int(earlier["head"][:, 2].sum())
        cuts = np.stack([calibrate(u, x[:, :, 0], total) for u, x in ((a, first), (b, second))])
        lines = [
            dict(fit=k, method=t, confidence=c, score=float(cuts[ix, i, j]))
            for ix, k in enumerate(("initial", "refined"))
            for i, t in enumerate(TAGS)
            for j, c in enumerate(COLUMNS)
        ]
        if act == "export":
            write("lupine_thresholds", lines)
        check(table("lupine_thresholds") == [{k: str(v) for k, v in row.items()} for row in lines])
    else:
        cuts = thresholds()
    answers = [
        grade(u, x, cut, earlier["verdict"], earlier["head"][:, 4].astype(bool))
        for u, x, cut in ((a, first, cuts[0]), (b, second, cuts[0]), (b, second, cuts[1]))
    ]
    data = pack(part, earlier, (first, second), answers)
    changes = []
    for m in (1, 2):
        for j, t in enumerate(FAMILY):
            i = j // 4
            switch = answers[0][:, j, 0] != answers[m][:, j, 0]
            old = answers[0][:, j, 0]
            kept = old & answers[m][:, j, 0]
            changed = (a["source"][:, i] != b["source"][:, i]).any((1, 2))
            changes.append(
                dict(
                    part=part,
                    fit=MODES[m],
                    name=t,
                    n=len(old),
                    threshold_changed=int(switch.sum()),
                    answer_changed=int((switch | (kept & changed)).sum()),
                    won=int((answers[m][:, j, 1] & ~answers[0][:, j, 1]).sum()),
                    lost=int((~answers[m][:, j, 1] & answers[0][:, j, 1]).sum()),
                )
            )
    data["movement"] = np.array(
        [[v[t] for t in ("threshold_changed", "answer_changed", "won", "lost")] for v in changes],
        dtype="i",
    )
    return data


def run(part, act):
    check(part in ("val", "eval") and act in ("export", "verify", "replay"))
    pre = "LUPINE-" + part.upper()
    check_seals(
        "LUPINE-PLAN",
        "LUPINE-FIT-PLAN",
        "LUPINE-ANSWER-PLAN",
        "LUPINE-CHECK-PLAN",
        "LUPINE-ANSWER",
        "LUPINE-GRADE",
        "LUPINE-PREVIOUS-CODE",
        "LUPINE-CHECK-CODE",
        "LUPINE-STATS",
        "LUPINE-GRADE-CODE",
        pre + "-PRIOR",
        pre + "-READ",
        pre + "-REFINED",
    )
    if part == "eval":
        thresholds()
    if act != "export":
        check_seals(pre + "-GRADED")
    label = "lupine_" + part + "_"
    path = RESULTS / (label + "titles.npz")
    check(path.exists() or act == "export")
    if act != "replay":
        data = freeze(part, act)
        print("frozen", part, save(path, data), flush=True)
        del data
    tables = {k: [] for k in ("answers", "named", "paired", "widths", "stopping")}
    with np.load(path) as f:
        check(tuple(f["answers"]) == NAMES and tuple(f["pointers"]) == ABOUT)
        for k in PANELS[part]:
            y = f[k]
            units, scores = summary(k, y)
            paired, widths = report(k, y)
            for key, rows in zip(tables, (scores, units, paired, widths), strict=False):
                tables[key].extend(rows)
            print(
                "paired",
                part,
                k,
                scores[len(NAMES) - 3 * len(FAMILY) + MAIN],
                units[len(ABOUT) - 2 * len(TAGS) + INDEX],
                flush=True,
            )
        n = sum(f[part][:, 0].astype(int).tolist())
        for i, row in enumerate(f["movement"]):
            s, t = divmod(i, len(FAMILY))
            tables["stopping"].append(
                dict(
                    part=part,
                    fit=MODES[s + 1],
                    name=FAMILY[t],
                    n=n,
                    threshold_changed=int(row[0]),
                    answer_changed=int(row[1]),
                    won=int(row[2]),
                    lost=int(row[3]),
                )
            )
    for name, rows in tables.items():
        key = label + name
        if act == "export":
            write(key, rows)
        check(table(key) == [{k: str(v) for k, v in row.items()} for row in rows])
        print("verified", act, key, len(rows), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
