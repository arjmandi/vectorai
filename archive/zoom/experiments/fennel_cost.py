"""Separate candidate slots from actual nonempty neural observations. No gold labels."""

import sys

import numpy as np

from src.caraway import TEST, TRAIN, records
from src.caraway_rank import LIMIT
from src.caraway_reader import BOUNDARY, captured
from src.chervil_store import path, public
from src.guten import check
from src.tulip import digest
from src.velocity_store import check_seals

from .common import write


def measure(which):
    split = TRAIN if which == "val" else TEST
    blocks = {(r["shard"], int(r["block"])): r for r in records("read_" + split)}
    total = np.zeros(6, "i8")
    n = 0
    for table in public(which + "_scores"):
        name = table["shard"]
        f = path(which, name)
        check(table["sha"] == digest(f))
        with np.load(f) as z:
            ix, bounds, points = z["rows"], z["parents"], z["sources"]
        old = None
        for i, j in enumerate(ix):
            block = j // BOUNDARY
            if block != old:
                x = captured(blocks[name, block])
                old = block
            a, b = bounds[i : i + 2]
            k = j % BOUNDARY * LIMIT
            rows = x["data"][k : k + LIMIT]
            count = b - a
            r = points[a:b]
            check(
                count <= LIMIT
                and np.array_equal(rows[:count, :2], r[:, 3:5])
                and not rows[count:].any()
            )
            live = rows[:, 2] > 0
            check(np.array_equal(live[:count], r[:, 3] < r[:, 4]))
            total += np.array(
                [
                    count,
                    live.sum(),
                    (r[:, 1] == r[:, 2]).sum(),
                    rows[:, 2].sum(),
                    rows[:, 5].sum(),
                    (r[:, 4] - r[:, 3]).sum(),
                ]
            )
            n += 1
    slots, reads, empty, used, pad, words = map(int, total)
    check(slots >= reads + empty)
    if which == "eval":
        check(
            all(
                value == sum(int(k[key]) for k in blocks.values())
                for key, value in (
                    ("reads", reads),
                    ("used", used),
                    ("padded", pad),
                    ("words", words),
                )
            )
        )
    return dict(
        part=which,
        n=n,
        limit=n * LIMIT,
        slots=slots,
        unfilled=n * LIMIT - slots,
        no_words=empty,
        no_pieces=slots - reads - empty,
        neural_reads=reads,
        words=words,
        wordpieces=used,
        padded=pad,
    )


def run(action):
    check(action in ("export", "verify"))
    check_seals(
        "CARAWAY-READ-TRAIN",
        "CARAWAY-READ-VALIDATION",
        "CHERVIL-VAL-SCORES",
        "CHERVIL-EVAL-SCORES",
        "FENNEL-COST-CODE",
    )
    if action == "verify":
        check_seals("FENNEL-COST")
    rows = [measure(k) for k in ("val", "eval")]
    if action == "export":
        write("fennel_cost", rows)
    import csv

    from src.data import RESULTS

    with (RESULTS / "fennel_cost.csv").open() as f:
        check(list(csv.DictReader(f)) == [{k: str(v) for k, v in row.items()} for row in rows])
    print("verified", action, rows)


if __name__ == "__main__":
    run(sys.argv[1])
