"""Score immutable response predictions and check both earlier sets of reference answers."""

import sys

import numpy as np

from src.bearings_bank import FOLDER
from src.data import RESULTS
from src.novel_control_grade import combine, grade
from src.novel_control_place import ARCHIVE
from src.response_audit import BOOKS, HOME, check, stamp
from src.response_display import displays, methods
from src.tulip import digest
from src.velocity_store import check_seals

from .bearings_grade import FIELDS, quality
from .hop_eval import Evidence
from .novel_control_grade import tags
from .novel_control_place import words_for
from .response_io import emit, rows, save
from .volume_data import full, gold

EXTRA = ("native_mass_t1_flat", "bm25", "v_log_t05_idf", "old_late", "old_local")


def one(b, item):
    path = HOME / f"{b}_forecast.npz"
    check(digest(path) == item["sha"])
    with np.load(path, allow_pickle=False) as z:
        data = dict(z)
    check(stamp(data) == item["predictions"])
    menu = methods()
    names = [m.name() for m in menu]
    check(names == list(data["labels"]))
    meta = Evidence(full(b), gold(b))
    words = words_for(b)
    truth = tags(b, len(words))
    check(meta.strict.all() and meta.aligned.all() and truth.eligible.all())
    check(np.array_equal(meta.lengths, words) and np.array_equal(truth.required, meta.needed))
    check(len(words) == int(item["paragraphs"]) and meta.n == int(item["questions"]))
    rank = dict(zip(names, data["orders"], strict=True))
    with np.load(FOLDER / f"{b}-orders.npz", allow_pickle=False) as old:
        legacy = rank["hidden__hidden__hidden__legacy"]
        check(
            np.array_equal(legacy, old["pooled"]),
            "hidden rank mismatch",
            b,
            int(np.sum(legacy != old["pooled"])),
        )
        rank.update({name: old[name] for name in EXTRA})
    value = np.stack([quality(meta, v) for v in rank.values()], axis=1)
    first3 = np.stack([np.sort(v[:, :3], axis=1) for v in rank.values()], axis=1)
    # Anonymous per-question choices let a reader audit whether the set itself changed.
    reads = dict(
        labels=np.array(list(rank)),
        fields=np.array(FIELDS),
        book=np.full(meta.n, b, dtype="i"),
        hops=meta.hops,
        required=meta.needed,
        values=value,
        top=first3,
    )
    placements = {s: grade(truth, displays(data, menu, s), words) for s in ARCHIVE}
    return reads, placements


def prior(info, panels):
    check(len(info["book"]) == 406)
    earlier = {(r["book"], r["method"], r["subset"]): r for r in rows("bearings_quality")}
    report = []
    for b in (*BOOKS, "pooled"):
        own = info["book"] == b if b != "pooled" else np.ones(406, dtype=bool)
        for tag, mask in (("all", own), ("four", own & (info["hops"] == 4))):
            if not np.any(mask):
                continue
            for name in (*EXTRA, "pooled"):
                new = "hidden__hidden__hidden__legacy" if name == "pooled" else name
                idx = list(info["labels"]).index(new)
                row = earlier[str(b), name, tag]
                actual = info["values"][mask, idx].mean(axis=0)
                drift = max(abs(float(row[k]) - a) for k, a in zip(FIELDS, actual, strict=True))
                check(int(row["n"]) == int(mask.sum()) and drift < 1e-10)
                report.append(
                    dict(book=b, record=name, subset=tag, requests=int(mask.sum()), max_delta=drift)
                )
    for stage, data in panels.items():
        with np.load(RESULTS / f"novel_controls_{stage}.npz", allow_pickle=False) as z:
            include = np.isin(z["book"], BOOKS)
            for k in ("book", "eligible", "required", "limit", "ceiling"):
                check(np.array_equal(data[k], z[k][include]), k)
            check(data["eligible"].all() and np.array_equal(info["book"], data["book"]))
    return report


def run(act):
    check(act in ("export", "verify"))
    check_seals(
        "RESPONSE-READ",
        "RESPONSE-REPLAY",
        "RESPONSE-GRADE-PLAN",
        "RESPONSE-GRADE-CODE",
        "RESPONSE-READ-CODE",
        "BEARINGS-RANKS",
        "BEARINGS-RESULTS",
        "NOVEL-CONTROLS-PANELS",
        "NOVEL-CONTROLS-INPUTS",
        "NOVEL-CONTROLS-TAIL-PANELS",
        "NOVEL-CONTROLS-SOURCES",
    )
    if act == "verify":
        check_seals("RESPONSE-GRADED")
    table = {int(r["book"]): r for r in rows("response_predictions")}
    reads, stages = [], {s: [] for s in ARCHIVE}
    for b in BOOKS:
        result, show = one(b, table[b])
        reads.append(result)
        for stage, points in show.items():
            stages[stage].append(points)
        print(act, b, len(result["book"]), len(result["labels"]), flush=True)
    data = {}
    for k, item in reads[0].items():
        if k in ("labels", "fields"):
            check(all(np.array_equal(r[k], item) for r in reads))
            data[k] = item
        else:
            data[k] = np.concatenate([r[k] for r in reads])
    panels = {k: combine(v) for k, v in stages.items()}
    checks = prior(data, panels)
    for k, tables in (("rank", data), *panels.items()):
        save(RESULTS / f"response_{k}.npz", tables, act)
    emit("audit", checks, act)
    print(act, len(checks), sum(data["hops"] == 4), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
