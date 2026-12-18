"""Grade sealed preference profiles. Selection and application are separate processes."""

import sys

import numpy as np

from src.caraway import normalized
from src.caraway_stats import aggregate, group_ids, ordered
from src.chervil_labels import tags
from src.data import RESULTS
from src.guten import check
from src.jute_grade import ceilings, gold, outcomes
from src.jute_stats import CASES, NAMES, PATHS, apply, report
from src.lupine_grade import fresh, header
from src.lupine_stats import unpack
from src.mulberry import Page
from src.oregano import ARMS
from src.oregano_records import observed
from src.oregano_stats import ADDED, POINTERS
from src.sumac_data import table
from src.tarragon_stats import PANELS
from src.tulip import save
from src.velocity_store import check_seals

from .common import write
from .jute_collect import reopen
from .lupine_previous import read
from .oregano_decide import restore
from .oregano_grade import before, earlier


def offsets():
    check_seals("JUTE-VAL-GRADED")
    z = table("jute_val_choices")
    check(tuple((r["arm"], r["reward"]) for r in z) == CASES)
    return [int(r["offset"]) for r in z]


def group(part):
    shift = None if part == "val" else offsets()
    z = reopen(part)
    past = read(part)
    current = restore(part)
    check(str(past["records"]) == str(current["records"]) == str(z["records"]))
    old = earlier(part, past)
    scores = []
    more = []
    reference = []
    titles = []
    counts = []
    for i, (records, (s, u, title, seen, t)) in enumerate(
        zip(observed(part), tags(part), strict=True)
    ):
        r = records[0]
        check((r.shard, r.j, normalized(r.s["title"])) == (s, u, title))
        check(np.array_equal(past["head"][i], header(t)) and seen == past["flags"][i])
        titles.append(title)
        reference.append([fresh(v, i, t) for v in old[:2]])
        more.append(fresh(current, i, t))
        page = Page.from_reader(r)
        actual = gold(page, r.bits, t.text)
        multi = bool(header(t)[4])
        scores.append([outcomes(z, i, a, actual, multi) for a in range(len(ARMS))])
        counts.append([ceilings(page, p, actual) for p in records])
        if i % 1000 == 0:
            print(part, i, flush=True)
    check(np.array_equal(group_ids(titles), past["groups"]))
    y = before(part, past, old, np.stack(reference, axis=1))
    base, priors, _ = unpack(y)
    prior = np.concatenate([priors, np.stack(more)], axis=1)
    n = len(past["groups"])
    v = np.column_stack([base, prior.reshape(n, -1)])
    with np.load(RESULTS / f"oregano_{part}_titles.npz") as f:
        check(tuple(f["pointers"]) == POINTERS)
        flags = past["flags"]
        for k, j in zip(PANELS[part], (np.ones(n, bool), flags, ~flags), strict=False):
            check(
                np.array_equal(
                    ordered(aggregate(group_ids(past["groups"][j]), v[j])), ordered(f[k][:, :ADDED])
                )
            )
    return apply(part, past, prior, z, np.stack(scores), np.stack(counts), shift)


def run(part, act):
    check(part in ("val", "eval") and act in ("export", "verify", "replay"))
    check_seals(
        "JUTE-PLAN",
        "JUTE-CORE",
        "JUTE-COLLECT-CODE",
        "JUTE-STATS",
        "JUTE-GRADE-CODE",
        "JUTE-" + part.upper() + "-COUNTS",
        "OREGANO-" + part.upper() + "-GRADED",
        "CHICORY-CODE",
        "OREGANO-GRADE-CODE",
    )
    if part == "eval":
        offsets()
    if act != "export":
        check_seals("JUTE-" + part.upper() + "-GRADED")
    name = f"jute_{part}_"
    path = RESULTS / (name + "titles.npz")
    tables = {}
    if act != "replay":
        tables["choices"], d = group(part)
        if act == "export":
            print("sealed", part, save(path, d), flush=True)
        else:
            with np.load(path) as f:
                check(set(d) == set(f) and all(np.array_equal(f[k], v) for k, v in d.items()))
        del d
    outputs = ("summary", "paired", "bounds")
    for x in outputs:
        tables[x] = []
    with np.load(path) as f:
        check(tuple(f["names"]) == NAMES and tuple(f["paths"]) == PATHS)
        for k in PANELS[part]:
            for x, v in zip(outputs, report(k, f[k]), strict=True):
                tables[x].extend(v)
    for k, data in tables.items():
        key = name + k
        if act == "export":
            write(key, data)
        check(table(key) == [{a: str(v) for a, v in r.items()} for r in data])
        print("verified", key, len(data), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
