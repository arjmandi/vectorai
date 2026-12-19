"""Score original and compact components after locking the address and query rankings."""

import sys

import numpy as np

from src.data import RESULTS
from src.novel_control_grade import combine, grade
from src.novel_control_place import ARCHIVE
from src.response_audit import BOOKS, check, stamp
from src.response_cross import menu
from src.response_display import displays
from src.tulip import digest
from src.velocity_store import check_seals

from .bearings_grade import FIELDS, quality
from .hop_eval import Evidence
from .novel_control_grade import tags
from .novel_control_place import words_for
from .response_full_run import HOME_FULL
from .response_io import emit, rows, save
from .response_report import saved
from .volume_data import full, gold


def score(b, data):
    methods = menu()
    check(list(data["labels"]) == [m.name() for m in methods])
    targets = Evidence(full(b), gold(b))
    price = words_for(b)
    truth = tags(b, len(price))
    check(truth.eligible.all() and targets.strict.all() and targets.aligned.all())
    check(np.array_equal(targets.needed, truth.required) and np.array_equal(price, targets.lengths))
    order = data["orders"]
    check(order.shape == (len(methods), targets.n, 32))
    result = dict(
        labels=data["labels"],
        fields=np.array(FIELDS),
        book=np.full(targets.n, b, dtype="i"),
        hops=targets.hops,
        required=targets.needed,
        values=np.stack([quality(targets, a) for a in order], axis=1),
        top=np.sort(order[:, :, :3], axis=2).transpose(1, 0, 2),
    )
    return result, {s: grade(truth, displays(data, methods, s), price) for s in ARCHIVE}


def source(b, item):
    path = HOME_FULL / f"{b}_forecast.npz"
    check(int(item["book"]) == b and digest(path) == item["sha"])
    with np.load(path, allow_pickle=False) as z:
        data = dict(z)
    check(stamp(data) == item["predictions"])
    check(
        len(data["labels"]) == int(item["readers"])
        and data["orders"].shape[1] == int(item["questions"])
    )
    return score(b, data)


def compare(stage, data):
    old = saved(stage)
    check(set(old) == set(data))
    indices = {k: j for j, k in enumerate(old["labels"])}
    common = [(i, indices[k]) for i, k in enumerate(data["labels"]) if k in indices]
    check(len(common) == 48)
    i, j = map(list, zip(*common, strict=True))
    for k in data:
        if k in ("labels", "groups"):
            new, before = data[k][i], old[k][j]
        elif k in ("top", "values", "hits", "count", "used"):
            new, before = data[k][:, i], old[k][:, j]
        else:
            new, before = data[k], old[k]
        check(np.array_equal(new, before), stage, k)
        yield dict(stage=stage, kind=k, matched=new.size)


def pool(results):
    data = {}
    for k, v in results[0].items():
        if k in ("labels", "fields"):
            check(all(np.array_equal(r[k], v) for r in results))
            data[k] = v
        else:
            data[k] = np.concatenate([r[k] for r in results])
    check(len(data["book"]) == 406 and sum(data["hops"] == 4) == 105)
    return data


def run(act):
    check(act in ("export", "verify"))
    check_seals(
        "RESPONSE-FULL-DISPLAY",
        "RESPONSE-FULL-DISPLAY-CODE",
        "RESPONSE-FULL-DISPLAY-AGAIN",
        "RESPONSE-FULL-GRADE-CODE",
        "RESPONSE-FULL-CROSS-PLAN",
        "RESPONSE-GRADE-CODE",
        "RESPONSE-GRADED",
        "NOVEL-CONTROLS-INPUTS",
        "NOVEL-CONTROLS-SOURCES",
        "BEARINGS-RANKS",
    )
    if act == "verify":
        check_seals("RESPONSE-FULL-GRADED")
    table = {int(r["book"]): r for r in rows("response_full_predictions")}
    reads, stages = [], {s: [] for s in ARCHIVE}
    for b in BOOKS:
        main, views = source(b, table[b])
        reads.append(main)
        for k, r in views.items():
            stages[k].append(r)
        print(act, b, len(main["labels"]), len(main["book"]), flush=True)
    records = []
    for stage, data in dict(rank=pool(reads), **{s: combine(v) for s, v in stages.items()}).items():
        records.extend(compare(stage, data))
        save(RESULTS / f"response_full_{stage}.npz", data, act)
    emit("full_replicated", records, act)
    print(act, len(records), sum(item["matched"] for item in records), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
