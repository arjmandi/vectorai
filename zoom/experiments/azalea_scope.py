"""Training-only audit of address quality and exact sentence protection."""

from collections import Counter

import numpy as np

from src.azalea import shortlist
from src.azalea_scope import Guard
from src.guten import WIDTHS, Shelf
from src.guten_clauses import breaks
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .guten_capture import load
from .guten_data import catalog, inputs, require
from .guten_enroll import stored, target_file
from .rooted_data import tab


def examine(meta, d, task, g, levels):
    picked = shortlist(d)
    lengths = []
    for i, spans in enumerate(task.spans):

        def distances(a, b, selected, i=i):
            mid = (a + b - 1) // 2
            active = (d["left"][i, selected] <= mid) & (mid < d["right"][i, selected])
            touched = (d["lo"][i, selected] < b) & (a < d["hi"][i, selected])
            full = (d["lo"][i, selected] <= a) & (b <= d["hi"][i, selected])
            return bool(active.any()), bool(touched.any()), bool(full.any())

        for a, b, _ in spans:
            left, right = g.close(a, b)
            first, last = g.close(a, b, True)
            s32, t32, r32 = distances(a, b, np.arange(32))
            s8, t8, r8 = distances(a, b, picked[i])
            lengths.append(
                dict(
                    book=meta["book"],
                    item=i,
                    words=b - a,
                    guard=right - left,
                    sentence=last - first,
                    add=(a - left) + (right - b),
                    cues=g.cue[a:b].sum(),
                    start=levels[a],
                    end=levels[b],
                    both=(first == a and last == b),
                    sentences=g.sentence[b - 1] - g.sentence[a] + 1,
                    region=s32,
                    probed=s8,
                    touch=t32,
                    part=t8,
                    inside=r32,
                    observed=r8,
                )
            )
    return lengths


def main():
    check_seals(
        "AZALEA-PLAN",
        "AZALEA-CORE",
        "AZALEA-TRAIN-CAPTURE",
        "AZALEA-SCOPE",
        "GUTEN-LEARNING",
        "GUTEN-OBSERVATIONS",
        "GUTEN-MATCH",
    )
    records = []
    totals = []
    details = []
    for m, r in zip(catalog("train"), tab("guten_learning"), strict=True):
        require(r["book"] == m["book"] and r["sha"] == digest(target_file(m)))
        shelf = Shelf.build(inputs(m).chunks)
        _, d = load(m)
        guard = Guard.from_shelf(shelf)
        task = stored(m)
        require(len(task.spans) == 30)
        levels = breaks(shelf)
        seq = examine(m, d, task, guard, levels)
        counts = Counter(r["item"] for r in seq)
        require(sum(len(z) for z in task.spans) == len(seq))
        records.append(
            dict(
                book=m["book"],
                n=len(task.spans),
                found=len(counts),
                spans=len(seq),
                **guard.certificates(),
            )
        )
        details.extend(seq)
        for limit in WIDTHS:
            yes = {}
            for name in (
                "words",
                "guard",
                "sentence",
                "region",
                "probed",
                "touch",
                "part",
                "inside",
                "observed",
            ):

                def good(r, name=name, limit=limit):
                    return (
                        r[name] <= limit
                        if name in ("words", "guard", "sentence")
                        else r["guard"] <= limit and r[name]
                    )

                yes[name] = len({r["item"] for r in seq if good(r)})
            addressable = sum(any((b - a) <= limit for a, b, _ in s) for s in task.spans)
            require(yes["words"] == addressable and yes["sentence"] <= yes["guard"] <= addressable)
            totals.append(dict(book=m["book"], width=limit, n=len(task.spans), **yes))
        print(m["book"], len(records), len(details), flush=True)
    require(len(records) == 24 and sum(x["n"] for x in records) == 720)
    write("azalea_geometry", records)
    write("azalea_limits", totals)
    write("azalea_training", details)
    print("verified", len(records), len(details), sum(x["words"] for x in records))


if __name__ == "__main__":
    main()
