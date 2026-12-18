"""Convert fixed evidence addresses to sealed greedy answers. Never import an answer key."""

import json
from time import perf_counter as clock

import numpy as np

from src.data import CACHE
from src.freesia import prepare
from src.freesia_book import PRIMARY, panel, schedule, verify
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

HOME = CACHE / "poppy"


def file(m, phase):
    return HOME / (phase + "-" + m["book"] + ".npz")


def records(m, index):
    source = tab("azalea_val_displays")[index]
    r = tab("magnolia_val_displays")[index]
    return [("azalea", azalea(m, source)), ("magnolia", magnolia(m, r))]


def requests(m, index, t):
    b = inputs(m)
    groups = records(m, index)
    p = prepare(Shelf.build(b.chunks), b.questions, groups, PRIMARY, t)
    check(len(p.names) == 222 and p.names[-2:] == ("displaced", "blank") and p.lookup.size == 19980)
    return p


def restore(m, r):
    f = file(m, r["phase"])
    check(m["book"] == r["book"] and m["input"] == r["input"] and digest(f) == r["sha"])
    with np.load(f) as z:
        return dict(z)


def capture(m, phase, index, t, net):
    from .freesia_speed import run

    start = clock()
    f = file(m, phase)
    memo = f.with_suffix(".json")
    p = requests(m, index, t)
    indices, table, signatures = schedule(p)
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
    check(len(indices) == len(p.ids))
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


def main():
    phase = "val"
    check_seals(
        "POPPY-PLAN",
        "POPPY-READ-CODE",
        "FREESIA-RECORD",
        "FREESIA-PROBE-CODE",
        "FREESIA-DEVICE",
        "FREESIA-SCHEDULE",
        "FREESIA-READ-CODE",
        "MAGNOLIA-INPUT-CODE",
        "MAGNOLIA-DEVICE",
        "AZALEA-VAL-DISPLAYS",
        "AZALEA-DISPLAY-CODE",
        "MAGNOLIA-VAL-DISPLAYS",
        "MAGNOLIA-DISPLAY-CODE",
        "GUTEN-DATA",
    )
    HOME.mkdir(exist_ok=True, parents=True)
    t = tokenizer()
    net = load()
    rows = []
    for j, m in enumerate(catalog("val")):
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
    check(len(rows) == 16)
    write("poppy_" + phase + "_reads", rows)
    print(
        "verified",
        phase,
        sum(r["logical"] for r in rows),
        sum(r["computed"] for r in rows),
        flush=True,
    )


if __name__ == "__main__":
    main()
