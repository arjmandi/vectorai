"""Summarize estimated cost and attainable resolution using training data alone."""

import sys

import numpy as np

from src.azalea_scope import Guard
from src.gardenia import Cells, cores
from src.guten import WIDTHS, Shelf, check
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .guten_capture import load
from .guten_data import catalog, inputs
from .guten_enroll import stored, target_file
from .rooted_data import tab

CUTS = ((1, None), (1, 32), (8, 40), (12, 32), (16, 24), (5, 16))


def budgets(name, a, b, g):
    original = [b - a, g.close(a, b)[1] - g.close(a, b)[0]]
    return {
        f"{name}_{tag}_{w}": int(n <= w)
        for n, tag in zip(original, ("raw", "closed"), strict=True)
        for w in WIDTHS
    }


def analyze(cells, g, z, regions):
    metrics = []
    exact = []
    for i, spans in enumerate(z.spans):
        check(len(spans) <= 1)
        if spans:
            a, b, _ = spans[0]
            left, r = cells.locate([[a, b]])[0]
            c, e = cells.limits[[left, r]]
            exact.append(
                dict(
                    n=1,
                    left=int(c == a),
                    right=int(b == e),
                    match=int(c == a and b == e),
                    words=b - a,
                    padded=e - c,
                    cells=r - left,
                    **budgets("physical", a, b, g),
                    **budgets("aligned", c, e, g),
                )
            )
        for x in (0, 1):
            active = cells.active(regions[i], x)
            pairs = cells.intervals(active, 5)
            n = pairs[:, 1] - pairs[:, 0]
            for k in (1, 2, 3, 5):
                keep = pairs[n <= k]
                add = dict(
                    extra=x,
                    count=k,
                    calls=len(keep),
                    words=np.diff(cells.limits[keep]).sum(),
                    present=0,
                    short=0,
                    medium=0,
                    long=0,
                )
                if spans and np.any((keep[:, 0] == left) & (keep[:, 1] == r)):
                    u, v = g.close(c, e)
                    add.update(
                        present=1,
                        short=int(v - u <= 48),
                        medium=int(v - u <= 112),
                        long=int(v - u <= 224),
                    )
                metrics.append(add)
    return exact, metrics


def stats(records, by=()):
    for group in sorted({tuple(v[t] for t in by) for v in records}):
        rows = [v for v in records if tuple(v[t] for t in by) == group]
        val = {t: sum(int(r[t]) for r in rows) for t in rows[0] if t not in by}
        yield dict(**dict(zip(by, group, strict=True)), **val)


def main(mode):
    check_seals(
        "GARDENIA-PLAN",
        "GARDENIA-CHECK-CODE",
        "GUTEN-LEARNING",
        "GUTEN-OBSERVATIONS",
        "AZALEA-CORE",
        "AZALEA-SCOPE-CODE",
    )
    geometry = []
    measures = []
    for j, (m, r) in enumerate(zip(catalog("train"), tab("guten_learning"), strict=True)):
        check(m["book"] == r["book"] and digest(target_file(m)) == r["sha"])
        z = stored(m)
        shelf = Shelf.build(inputs(m).chunks)
        g = Guard.from_shelf(shelf)
        d = load(m)[1]
        areas = cores(d)
        for low, high in CUTS:
            cells = Cells.make(shelf, g, low, high)
            info, sizes = analyze(cells, g, z, areas)
            base = dict(book=m["book"], minimum=low, maximum=high or 0, questions=len(z.spans))
            geometry.append(dict(**base, blocks=len(cells.page), **next(stats(info))))
            measures.extend(dict(**base, **r) for r in stats(sizes, ("extra", "count")))
        print(j + 1, m["book"], len(geometry), flush=True)
    for k, data in (("geometry", geometry), ("prices", measures)):
        tag = "gardenia_" + k
        if mode == "export":
            write(tag, data)
        check(tab(tag) == [{k: str(v) for k, v in t.items()} for t in data])
    print("verified", len(geometry), len(measures))


if __name__ == "__main__":
    main(sys.argv[1])
