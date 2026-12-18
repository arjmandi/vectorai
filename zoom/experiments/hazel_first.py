"""Use only completed training measurements and the pre-existing fitting marks."""

import sys
from collections import Counter

from src.azalea_scope import Guard
from src.guten import Shelf, check
from src.hazel import MAX
from src.hazel_first import COUNT, POLICIES, first
from src.hazel_measure import contents, inputs, path
from src.sumac_data import table
from src.tulip import digest
from src.velocity_store import check_seals

from .common import write
from .guten_data import catalog
from .guten_data import inputs as read
from .guten_enroll import stored


def run(action):
    check(action in ("export", "verify"))
    check_seals("HAZEL-FIRST-PLAN", "HAZEL-FIRST-CORE", "HAZEL-FIRST-CODE", "GUTEN-MATCH")
    if action == "verify":
        check_seals("HAZEL-FIRST-COUNTS")
    heads = [dict(policy=p, depth=k + 1) for p in POLICIES for k in range(MAX)]
    starts = [Counter() for v in heads]
    ends = [Counter() for _ in range(4)]
    books = []
    for a, r in zip(catalog("train")[:COUNT], inputs("train")[:COUNT], strict=True):
        check(a["book"] == r["book"] and a["input"] == r["input"] and a["split"] == "train")
        sha = digest(path(r["book"]))
        rows, raw = contents(r, sha)
        g = Guard.from_shelf(Shelf.build(read(a).chunks))
        subject = stored(a)
        total = Counter()
        for row, d, ref in zip(rows, raw, subject.spans, strict=True):
            location, cuts, joint = first(row, d, g, ref)
            for s, z in zip(starts, [x for block in location for x in block], strict=True):
                s.update(z)
                s["n"] += 1
            for t, z in zip(ends, cuts, strict=True):
                t.update(z)
                t["max_gap"] = max(t["max_gap"], z["gap"])
                t["n"] += 1
            total.update(joint)
        books.append(dict(book=r["book"], n=len(rows), **total, sha=sha))
    check(all(v["n"] == 30 * COUNT for v in starts + ends))
    left = [dict(**k, **v) for k, v in zip(heads, starts, strict=True)]
    right = [dict(site=i + 1, **v) for i, v in enumerate(ends)]
    for tag, stats in (("starts", left), ("stops", right), ("books", books)):
        key = "hazel_first_" + tag
        if action == "export":
            write(key, stats)
        check(table(key) == [{k: str(v) for k, v in x.items()} for x in stats])
        print("verified", tag, len(stats))


if __name__ == "__main__":
    run(*sys.argv[1:])
