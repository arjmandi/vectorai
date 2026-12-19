"""Convert fixed evidence addresses to sealed greedy answers. Never import an answer key."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.data import CACHE
from src.freesia import prepare
from src.freesia_book import LEGACY, PRIMARY, panel, schedule, verify
from src.guten import Shelf, check
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .azalea_display import restore as azalea
from .common import write
from .freesia_probe import load
from .guten_data import catalog, inputs
from .magnolia_display import restore as magnolia
from .magnolia_inputs import tokenizer
from .rooted_data import tab

HOME = CACHE / "freesia"


def file(m, phase):
    return HOME / (phase + "-" + m["book"] + ".npz")


def records(m, phase, index):
    source = tab("azalea_test_displays")[index]
    data = [("azalea", azalea(m, source))]
    primary = LEGACY
    if phase == "combined":
        r = tab("magnolia_test_displays")[index]
        data.append(("magnolia", magnolia(m, r)))
        primary = PRIMARY
    else:
        check(phase == "legacy")
    return data, primary


def requests(m, phase, index, t):
    b = inputs(m)
    groups, primary = records(m, phase, index)
    p = prepare(Shelf.build(b.chunks), b.questions, groups, primary, t)
    check(len(p.names) == (89 if phase == "legacy" else 226))
    return p


def restore(m, r):
    f = file(m, r["phase"])
    check(m["book"] == r["book"] and m["input"] == r["input"] and digest(f) == r["sha"])
    with np.load(f) as z:
        return dict(z)


def prior(m, phase, index):
    if phase == "legacy":
        return None
    r = tab("freesia_legacy_reads")[index]
    check(r["phase"] == "legacy")
    return restore(m, r)


def capture(m, phase, index, t, net):
    from .freesia_speed import run

    start = clock()
    f = file(m, phase)
    memo = f.with_suffix(".json")
    p = requests(m, phase, index, t)
    previous = prior(m, phase, index)
    indices, table, signatures = schedule(p, previous)
    if memo.exists():
        r = json.loads(memo.read_bytes())
        check(r["inputs"] == p.key() and r["computed"] == len(indices) and r["phase"] == phase)
        verify(p, restore(m, r))
        return r
    rows = [p.ids[i] for i in indices]
    check(len(rows) > 0)
    begin = clock()
    answers, charges = run(net, rows, 96)
    end = clock()
    for i, seq in zip(indices, answers, strict=True):
        table[i, : len(seq)] = seq
    out = panel(p, table, signatures)
    if previous is not None:
        prev = previous["lookup"][:, :87]
        check(np.array_equal(previous["answers"][prev], table[out["lookup"][:, :87]]))
        check(
            np.array_equal(
                previous["answers"][previous["lookup"][:, -1]], table[out["lookup"][:, -1]]
            )
        )
    stage = f.with_suffix(".stage.npz")
    np.savez_compressed(stage, **out)
    stage.replace(f)
    row = dict(
        phase=phase,
        book=m["book"],
        input=m["input"],
        inputs=p.key(),
        questions=len(p.lookup),
        methods=len(p.names),
        logical=p.lookup.size,
        distinct=len(p.ids),
        computed=len(indices),
        earlier=len(p.ids) - len(indices),
        batches=len(charges),
        tokens=sum(map(len, rows)),
        logical_tokens=int(out["inlen"][p.lookup].sum()),
        above=int((out["inlen"][indices] > 512).sum()),
        max_length=int(out["inlen"][indices].max()),
        unknown=sum(seq.count(2) for seq in rows),
        answers=sum(map(len, answers)),
        capped=int(out["capped"][indices].sum()),
        logical_answers=int(out["outlen"][p.lookup].sum()),
        min_gap=min(g["min_gap"] for g in charges),
        padded=sum(g["padded"] for g in charges),
        steps=sum(g["scheduled"] for g in charges),
        setup=begin - start,
        generation=end - begin,
        storage=clock() - end,
        bytes=f.stat().st_size,
        sha=digest(f),
    )
    check(row["answers"] == sum(g["used"] for g in charges))
    verify(p, restore(m, row))
    tmp = memo.with_suffix(".stage.json")
    tmp.write_text(json.dumps(row, allow_nan=False))
    tmp.replace(memo)
    return row


def verify_sources(phase):
    check_seals(
        "FREESIA-PLAN",
        "FREESIA-RECORD",
        "FREESIA-PROBE-CODE",
        "FREESIA-DEVICE",
        "FREESIA-SCHEDULE",
        "FREESIA-READ-CODE",
        "MAGNOLIA-INPUT-CODE",
        "MAGNOLIA-DEVICE",
        "AZALEA-TEST-DISPLAYS",
        "AZALEA-DISPLAY-CODE",
        "GUTEN-DATA",
    )
    if phase == "combined":
        check_seals("FREESIA-LEGACY", "MAGNOLIA-TEST-DISPLAYS", "MAGNOLIA-DISPLAY-CODE")
    else:
        check(phase == "legacy")


def main(phase):
    verify_sources(phase)
    HOME.mkdir(exist_ok=True, parents=True)
    t = tokenizer()
    net = load()
    rows = []
    for j, m in enumerate(catalog("test")):
        row = capture(m, phase, j, t, net)
        rows.append(row)
        print(
            phase,
            j + 1,
            m["book"],
            row["computed"],
            row["earlier"],
            row["capped"],
            round(row["generation"], 3),
            round(row["min_gap"], 7),
            flush=True,
        )
    check(len(rows) == 60)
    write("freesia_" + phase + "_reads", rows)
    print(
        "verified",
        phase,
        sum(r["logical"] for r in rows),
        sum(r["computed"] for r in rows),
        flush=True,
    )


if __name__ == "__main__":
    main(sys.argv[1])
