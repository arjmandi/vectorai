"""Grade a sealed union without access from any window reader or predictive program."""

import sys

import numpy as np

from src.almond import LINK, exclusions, key, prefix, prompt
from src.caraway import TRAIN, normalized, path, read, records
from src.caraway_features import pages
from src.caraway_labels import Truth
from src.caraway_reader import WordReader
from src.caraway_stats import ordered
from src.chervil import stream
from src.chervil_labels import tags
from src.data import RESULTS
from src.guten import check
from src.jute_grade import gold
from src.jute_stats import CASES, LIMIT, PATHS
from src.kapok import ARMS, SIZES
from src.kapok_bank import stream as banks
from src.kapok_grade import BASE, CEILINGS, TASKS, bounds, package, report, unpack
from src.lupine_grade import HEAD, header
from src.mulberry import Page
from src.sumac_data import table
from src.tarragon_stats import PANELS
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write

PANELS_ALL = dict(PANELS, fit=("fit",))


def annotations(part):
    check(part in SIZES)
    if part != "fit":
        yield from tags(part)
        return
    for r in records("source"):
        if r["split"] != TRAIN:
            continue
        golds = read(path(r["shard"], "gold"), r["gold"])
        for j, ((s, k, seen), g) in enumerate(zip(pages(r), golds, strict=True)):
            if k == part:
                yield r["shard"], j, normalized(s["title"]), seen, Truth.make(s, g, part)


def exposure(s, earlier, z, before):
    check(
        all(
            value in before[k]
            for k, value in (
                ("title", key(normalized(s["title"]))),
                ("question", key(normalized(s["question"]))),
                ("prefix", key(prefix(s))),
            )
        )
    )
    k = prompt(s, z)
    return [earlier, k in before["prompt"], k in before["held"], True]


def gather(part):
    z = WordReader()
    check(table("almond_exclusions")[0]["sha"] == digest(LINK))
    before = exclusions()
    rows = []
    for p, b, (s, j, title, earlier, t) in zip(
        stream(part), banks(part), annotations(part), strict=True
    ):
        check((p.shard, p.j, normalized(p.s["title"])) == (s, j, title))
        check(
            all(
                (p.ids.searchsorted(v) == b.words[b.counts == k, :k]).all()
                for k in set(b.counts)
                for v in [b.orig[b.counts == k, :k]]
            )
        )
        goals = gold(Page.from_reader(p), p.bits, t.text)
        head = header(t) + exposure(p.s, earlier, z, before)
        rows.append((title, earlier, head, *bounds(b, p.w, goals)))
        if len(rows) % 1000 == 0:
            print(part, len(rows), flush=True)
    check(len(rows) == SIZES[part])
    return package(rows, PANELS_ALL[part])


def historical(part, data):
    if part == "fit":
        return
    check_seals("JUTE-" + part.upper() + "-GRADED")
    with np.load(RESULTS / f"jute_{part}_titles.npz") as f:
        check(tuple(f["paths"]) == PATHS)
        for k in PANELS_ALL[part]:
            a = data[k]
            b = f[k]
            past = b[:, LIMIT:].reshape(len(b), 2, len(CASES), len(PATHS), 4)
            also = unpack(a)
            for arm in ARMS:
                old = past[:, :, CASES.index((arm, "list"))][
                    :, :, [PATHS.index(q) for q in ("window", "supported")]
                ]
                new = also[:, :, [CEILINGS.index(arm), CEILINGS.index("supported")]]

                def same(u, obs):
                    return ordered(np.column_stack([u[:, : len(HEAD)], obs.reshape(len(u), -1)]))

                check(np.array_equal(same(a, new), same(b, old)))


def run(part, act):
    check(part in SIZES and act in ("export", "verify", "replay"))
    check_seals(
        "KAPOK-PLAN",
        "KAPOK-BANK-PLAN",
        "KAPOK-GRADE",
        "KAPOK-GRADE-CODE",
        "KAPOK-" + part.upper() + "-BANK",
        "ALMOND-EXCLUDED",
    )
    if act != "export":
        check_seals("KAPOK-" + part.upper() + "-GRADED")
    name = f"kapok_{part}_"
    f = RESULTS / (name + "titles.npz")
    if act != "replay":
        d = gather(part)
        historical(part, d)
        if act == "export":
            print(part, "saved", save(f, d), flush=True)
        else:
            with np.load(f) as z:
                check(set(z) == set(d) and all(np.array_equal(z[k], v) for k, v in d.items()))
        del d
    outputs = dict(ceilings=[], votes=[], bounds=[])
    with np.load(f) as z:
        check(
            tuple(z["names"]) == CEILINGS
            and tuple(z["base"]) == BASE
            and tuple(z["tasks"]) == TASKS
        )
        historical(part, z)
        for k in PANELS_ALL[part]:
            for out, rows in zip(outputs, report(k, z[k], z[k + "_supply"]), strict=True):
                outputs[out].extend(rows)
    for k, data in outputs.items():
        key = name + k
        if act == "export":
            write(key, data)
        check(table(key) == [{j: str(value) for j, value in row.items()} for row in data])
        print("verified", key, len(data), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
