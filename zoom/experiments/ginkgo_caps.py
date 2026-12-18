"""Reference-only ceilings. Check all six aligned proposal inventories in the original coordinates."""

import sys

import numpy as np

from src import borage, chervil_store
from src.almond_panel import READERS
from src.almond_read import MODES
from src.caraway import normalized
from src.caraway_stats import group_ids
from src.chervil_labels import tags
from src.data import CACHE
from src.ginkgo import LIMITS, caps
from src.guten import WIDTHS, check
from src.sumac_data import table
from src.tarragon_stats import PANELS, SIZES
from src.tulip import digest, save
from src.velocity_store import check_seals

from .almond_decide import tag
from .almond_history import check_source
from .common import write


def path(part):
    check(part in ("val", "eval"))
    return CACHE / ("ginkgo-bounds-" + part + ".npz")


def materials(part):
    sources = [chervil_store.requests(part), *[borage.requests(part, r) for r in READERS[1:]]]
    labels, flags, counts, ceilings = [], [], [], []
    for i, (*entries, mark) in enumerate(zip(*sources, tags(part), strict=True)):
        s, u, title, seen, t = mark
        ref = entries[-1]
        for x in entries:
            check(
                (x.shard, x.j, normalized(x.title)) == (s, u, title) and x.question == ref.question
            )
            check(
                x.w == ref.w
                and all(
                    np.array_equal(getattr(x, k), getattr(ref, k))
                    for k in ("bits", "cs", "ids", "src", "prob")
                )
            )
        labels.append(title)
        flags.append(seen)
        counts.append([1, bool(t.long), bool(t.short), bool(t.text)])
        ceilings.append(caps(entries, t))
        if (i + 1) % 500 == 0:
            print("priced", part, i + 1, flush=True)
    check((len(labels), len(set(labels))) == SIZES[part])
    return dict(
        groups=group_ids(labels),
        flags=np.asarray(flags),
        head=np.asarray(counts, "i1"),
        limits=np.array(LIMITS),
        costs=np.stack(ceilings),
    )


def restore(part):
    check_seals("GINKGO-" + part.upper() + "-CAPS")
    f = path(part)
    check(digest(f) == table("ginkgo_" + part + "_caps")[0]["sha"])
    with np.load(f) as z:
        check(tuple(z["limits"]) == LIMITS)
        return dict(z)


def summarize(part, stats, sha):
    rows = []
    ref = table("basil_" + part + "_summary")
    flags = stats["flags"]
    for k, sub in zip(PANELS[part], (np.ones(len(flags), bool), flags, ~flags), strict=False):
        h = stats["head"][sub].sum(0)
        data = stats["costs"][sub].sum(0)
        n = len(np.unique(stats["groups"][sub]))
        for j, w in enumerate(WIDTHS):
            a = dict(zip(LIMITS, map(int, data[:, j]), strict=True))
            (old,) = [t for t in ref if t["part"] == k and t["width"] == str(w)]
            check(int(old["titles"]) == n and int(old["n"]) == h[0])
            check(all(a["text_" + p] == int(old[p]) for p in ("cue", "wide")))
            rows.append(
                dict(
                    part=k,
                    width=w,
                    n=int(h[0]),
                    titles=n,
                    long_gold=int(h[1]),
                    short_gold=int(h[2]),
                    text_gold=int(h[3]),
                    **a,
                    sha=sha,
                )
            )
    return rows


def run(part, action):
    check(action in ("export", "verify", "replay"))
    check_source(part)
    check_seals(
        "GINKGO-PLAN",
        "GINKGO-BOUNDS",
        "GINKGO-CAPS-CODE",
        "BASIL-" + part.upper() + "-GRADED",
        *[tag(m, part + "_scores") for m in MODES],
    )
    f = path(part)
    check(action == "export" or f.exists())
    if action == "replay":
        y = restore(part)
    else:
        y = materials(part)
        save(f, y)
    summary = summarize(part, y, digest(f))
    k = "ginkgo_" + part + "_caps"
    if action == "export":
        write(k, summary)
    check(table(k) == [{t: str(x) for t, x in row.items()} for row in summary])
    print("verified", part, action, len(summary), summary[0]["sha"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
