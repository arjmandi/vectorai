"""Reproduce the previous grade at every title and add the sealed four-role decisions."""

import sys

import numpy as np

from src.caraway_stats import aggregate, group_ids, ordered
from src.chervil_field import threshold
from src.chervil_labels import tags
from src.data import RESULTS
from src.guten import check
from src.lupine_grade import fresh, grade, header
from src.lupine_stats import ABOUT, NAMES
from src.oregano_answer import COLUMNS, INDEX, TAGS
from src.oregano_stats import ANS, POINTERS, pack, report, summary
from src.sumac_data import table
from src.tarragon_stats import PANELS
from src.tulip import save
from src.velocity_store import check_seals

from .common import write


def thresholds():
    check_seals("OREGANO-VAL-GRADED")
    z = table("oregano_thresholds")
    keys = [(t, c) for t in TAGS for c in COLUMNS]
    check([(r["method"], r["confidence"]) for r in z] == keys)
    return np.array([float(r["score"]) for r in z]).reshape(len(TAGS), len(COLUMNS))


def earlier(part, prev):
    from .lupine_check import read as revised
    from .lupine_grade import thresholds as prior
    from .lupine_read import restore

    a, b = restore(part), revised(part)
    check(str(prev["records"]) == str(a["records"]) == str(b["records"]))
    return a, b, prior()


def before(part, past, old, raw):
    a, b, cut = old
    v = past["verdict"]
    multi = past["head"][:, 4].astype(bool)
    choices = [
        grade(x, y, t, v, multi)
        for x, y, t in ((a, raw[0], cut[0]), (b, raw[1], cut[0]), (b, raw[1], cut[1]))
    ]
    n = len(past["groups"])
    y = np.column_stack(
        [
            past["head"],
            *[t.reshape(n, -1) for t in (past["past_raw"], *raw, past["past"], *choices)],
        ]
    ).astype("i1")
    flags = past["flags"]
    with np.load(RESULTS / f"lupine_{part}_titles.npz") as f:
        check(tuple(f["answers"]) == NAMES and tuple(f["pointers"]) == ABOUT)
        for k, j in zip(PANELS[part], (np.ones(n, bool), flags, ~flags), strict=False):
            check(np.array_equal(ordered(aggregate(group_ids(past["groups"][j]), y[j])), f[k]))
    return y


def cuts(d, r, total):
    check(len(r) == 887 and len(d["sizes"]) == 887)
    return np.array(
        [
            [
                threshold(d["scores"][:, i, j], r[:, i, 0], total, d["sizes"][:, i] > 0)
                for j in range(len(COLUMNS))
            ]
            for i in range(len(TAGS))
        ]
    )


def calibration(part, d, r, past):
    out = []
    p = np.exp(d["scores"][:, :, 0])
    check(p.max() <= 1.0 + 1e-10)
    y = r[:, :, 0]
    for k, j in zip(
        PANELS[part], (np.ones(len(r), bool), past["flags"], ~past["flags"]), strict=False
    ):
        for i, t in enumerate(TAGS):
            if t.endswith(("independent", "rank")):
                continue
            bins = np.minimum(9, (10 * p[:, i]).astype(int))
            for h in range(-1, 10):
                ok = j if h < 0 else j & (bins == h)
                if not ok.any():
                    continue
                out.append(
                    dict(
                        part=k,
                        method=t,
                        bin=h,
                        n=int(ok.sum()),
                        correct=int(y[ok, i].sum()),
                        mean_score=p[ok, i].mean(),
                        observed=y[ok, i].mean(),
                        brier=((p[ok, i] - y[ok, i]) ** 2).mean(),
                    )
                )
    return out


def freeze(part, act, d=None):
    from .lupine_previous import read
    from .oregano_decide import restore

    past = read(part)
    d = restore(part) if d is None else d
    check(str(past["records"]) == str(d["records"]))
    old = earlier(part, past)
    raw = []
    prior = []
    count = []
    titles = []
    for i, (_, _, title, seen, t) in enumerate(tags(part)):
        check(np.array_equal(past["head"][i], header(t)) and past["flags"][i] == seen)
        titles.append(title)
        raw.append(fresh(d, i, t))
        prior.append([fresh(x, i, t) for x in old[:2]])
        compatible = np.isin(d["sizes"][i], [len(u) for u in t.text]) & (d["sizes"][i] > 0)
        count.append(np.column_stack([compatible, compatible & header(t)[4]]))
    check(np.array_equal(group_ids(titles), past["groups"]))
    y = before(part, past, old, np.stack(prior, axis=1))
    r = np.stack(raw)
    if part == "val":
        cut = cuts(d, r, int(past["head"][:, 2].sum()))
        note = [
            dict(method=t, confidence=c, score=float(cut[i, j]))
            for i, t in enumerate(TAGS)
            for j, c in enumerate(COLUMNS)
        ]
        if act == "export":
            write("oregano_thresholds", note)
        if act != "probe":
            check(
                table("oregano_thresholds") == [{k: str(v) for k, v in row.items()} for row in note]
            )
    else:
        cut = thresholds()
    final = grade(d, r, cut, past["verdict"], past["head"][:, 4].astype(bool))
    return pack(part, past, y, r, final, np.stack(count)), calibration(part, d, r, past)


def run(part, act):
    check(part in ("val", "eval") and act in ("export", "verify", "replay"))
    pre = "OREGANO-" + part.upper()
    check_seals(
        "OREGANO-ANSWER-PLAN",
        "OREGANO-FIELD",
        "OREGANO-DECIDE-CODE",
        pre + "-CHOICES",
        "OREGANO-STATS",
        "OREGANO-GRADE-CODE",
        "LUPINE-GRADE-CODE",
        "LUPINE-GRADE",
        "LUPINE-STATS",
        "LUPINE-" + part.upper() + "-GRADED",
    )
    if part == "eval":
        thresholds()
    if act != "export":
        check_seals(pre + "-GRADED")
    label = "oregano_" + part + "_"
    path = RESULTS / (label + "titles.npz")
    tables = dict()
    if act != "replay":
        data, tables["calibration"] = freeze(part, act)
        if act == "export":
            print("graded", part, save(path, data), flush=True)
        else:
            with np.load(path) as f:
                check(all(np.array_equal(f[k], v) for k, v in data.items()))
        del data
    for name in ("named", "answers", "paired", "widths"):
        tables[name] = []
    with np.load(path) as f:
        check(tuple(f["answers"]) == ANS and tuple(f["pointers"]) == POINTERS)
        for k in PANELS[part]:
            units, scores = summary(k, f[k])
            pair, width = report(k, f[k])
            for name, rows in zip(
                ("named", "answers", "paired", "widths"), (units, scores, pair, width), strict=True
            ):
                tables[name].extend(rows)
            print(k, scores[4 * INDEX], units[INDEX], flush=True)
    for k, rows in tables.items():
        name = label + k
        if act == "export":
            write(name, rows)
        check(table(name) == [{k: str(v) for k, v in row.items()} for row in rows])
        print("verified", name, len(rows), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
