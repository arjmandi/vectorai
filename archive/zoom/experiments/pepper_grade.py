"""Independent event-hit checks after sealing. Retain the full earlier comparison."""

import sys

import numpy as np

from src import borage, pepper
from src import saffron_stats as old
from src.basil_labels import TAGS
from src.caraway import normalized
from src.caraway_labels import visible_gold
from src.chervil_labels import tags
from src.data import RESULTS
from src.guten import check
from src.pepper_grade import FIELDS, choice, describe, inspect, paired, shape
from src.tulip import save
from src.velocity_store import check_seals

from .basil_grade import events
from .common import write
from .fennel_choose import public
from .pepper_place import read
from .saffron_choices import saved
from .tarragon_place import inputs


def generate(part, d, ceilings):
    ref, flag = saved(part)
    z = read(part)
    issued = inputs("trained", part)[1]
    result = dict(names=np.asarray(pepper.NAMES))
    extra = ["proposal_" + t + "_" + str(j) for t in FIELDS for j in range(len(pepper.NAMES))]
    panels = old.PANELS[part]

    def stream():
        prior = events(part, ref, flag)
        for j, (e, (s, pos, title, seen, t), row) in enumerate(
            zip(borage.requests(part), tags(part), prior, strict=True)
        ):
            check((e.shard, e.j, normalized(e.title)) == (s, pos, title))
            source, yes, sizes, a, oracle, memory = row
            check(source == title and yes == seen)
            measures = inspect(e, issued[j], t, ref[j, 0], z[j], a, oracle, visible_gold(t, e.ids))
            if not j:
                result["measures"] = np.array(list(measures))
            check(list(measures) == list(result["measures"]))
            y = np.stack(list(measures.values()))
            for k in panels if part == "val" else (panels[0], panels[1] if seen else panels[2]):
                if k + "_sum" not in result:
                    result[k + "_sum"] = np.zeros_like(y, dtype="d")
                result[k + "_sum"] += y
            oracle.update(zip(extra, np.concatenate([measures[t] for t in FIELDS]), strict=True))
            yield title, seen, sizes, a, oracle, memory

    table = old.pack(stream(), part, flag)
    for k in d:
        v = table[k]
        if k.endswith("_counts"):
            m = d[k].shape[1]
            stop = m + len(TAGS) * 3
            check(np.array_equal(v[:, m:stop], ceilings[k]))
            result[k] = v[:, stop:].copy()
            v = v[:, :m]
        if k == "limits":
            v = v[: len(d[k])]
        check(np.array_equal(v, d[k]))
    return result


def report(part, act):
    check(act in ("export", "replay", "verify") and part in ("val", "eval"))
    u = part.upper()
    check_seals(
        "PEPPER-PLAN",
        "PEPPER-PATH-PLAN",
        "PEPPER-CORE",
        "PEPPER-PLACE-CODE",
        "PEPPER-GRADE-CODE",
        "PEPPER-" + u + "-VIEWS",
        "SAFFRON-" + u + "-GRADED",
        "BASIL-" + u + "-GRADED",
    )
    if part == "eval":
        check_seals("PEPPER-VAL-GRADED")
    if act != "export":
        check_seals("PEPPER-" + u + "-GRADED")
    stem = "pepper_" + part + "_"
    path = RESULTS / (stem + "groups.npz")
    with np.load(RESULTS / ("saffron_" + part + "_groups.npz")) as f:
        prior = dict(f)
    with np.load(RESULTS / ("basil_" + part + "_groups.npz")) as f:
        bound = dict(f)
    if act != "replay":
        save(path, generate(part, prior, bound))
    with np.load(path) as f:
        d = dict(f)
    check(tuple(d["names"]) == pepper.NAMES)
    with np.load(RESULTS / "pepper_val_groups.npz") as f:
        selected = choice(shape(dict(f), "val")[0]["text"])
    print("choice", pepper.NAMES[selected], flush=True)
    records, contrasts = [], []
    for k in old.PANELS[part]:
        records.extend(describe(d, k, selected, prior))
        contrasts.extend(paired(d, k, selected, prior, bound))
        print("checked", k, len(records), len(contrasts), flush=True)
    for key, rows in [("screens", records), ("paired", contrasts)]:
        if act == "export":
            write(stem + key, rows)
        check(public(stem + key) == [{k: str(v) for k, v in row.items()} for row in rows])
    print("verified", part, act, flush=True)


if __name__ == "__main__":
    report(*sys.argv[1:])
