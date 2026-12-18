"""Join the closed address inventory to the immutable reference annotations after generation."""

import sys

import numpy as np

from src.caraway import normalized
from src.chervil import stream
from src.data import RESULTS
from src.guten import WIDTHS, check
from src.jute_grade import gold
from src.kapok import SIZES
from src.kapok_bank import stream as banks
from src.kapok_grade import matches
from src.kapok_grid import METRICS, STEPS, package, place, report
from src.kapok_response import interior, starts
from src.lupine_grade import header
from src.mulberry import Page
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import write
from .kapok_grade import PANELS_ALL, annotations


def gather(part):
    before = [v for v in table("kapok_resolution") if v["part"] == part and v["kind"] == "all"]
    counts = np.zeros((len(WIDTHS), 3), "i8")
    rows = []
    for p, b, (s, j, title, earlier, t) in zip(
        stream(part), banks(part), annotations(part), strict=True
    ):
        check((p.shard, p.j, normalized(p.s["title"])) == (s, j, title))
        outer = interior(b, p)
        x, y = starts(outer, 16)
        possible = (outer[:, 1] - outer[:, 0])[:, None] <= np.asarray(WIDTHS)
        counts[:, 0] += possible.sum(0)
        counts[:, 1] += ((y == x) & possible).sum(0)
        counts[:, 2] += (y - x).sum(0)
        goals = gold(Page.from_reader(p), p.bits, t.text)
        good = matches(b, goals)
        rows.append((title, earlier, header(t)[4], *place(outer[good], b.cost[good], True)))
        if len(rows) % 2000 == 0:
            print(part, len(rows), flush=True)
    check(len(rows) == SIZES[part])
    for w, row, c in zip(WIDTHS, before, counts, strict=True):
        check(
            w == int(row["width"])
            and list(c) == [int(row[k]) for k in ("one_run", "lost", "grid_points")]
        )
    return package(rows, PANELS_ALL[part])


def run(act):
    check(act in ("export", "verify", "replay"))
    check_seals(
        "KAPOK-GRID-PLAN",
        "KAPOK-GRID-CORE",
        "KAPOK-GRID-CODE",
        "KAPOK-GRADE",
        "KAPOK-GRADE-CODE",
        "KAPOK-RESOLUTION",
        "KAPOK-RESPONSE",
        "KAPOK-CORE",
        *["KAPOK-" + q.upper() + "-GRADED" for q in SIZES],
    )
    if act != "export":
        check_seals("KAPOK-GRID")
    stats = []
    for part in SIZES:
        path = RESULTS / f"kapok_{part}_grid.npz"
        if act != "replay":
            d = gather(part)
            if act == "export":
                print(part, save(path, d), flush=True)
            else:
                with np.load(path) as f:
                    check(set(d) == set(f) and all(np.array_equal(f[k], v) for k, v in d.items()))
        reference = table("kapok_" + part + "_ceilings")
        with np.load(path) as f:
            check(
                tuple(f["steps"]) == STEPS
                and tuple(f["widths"]) == WIDTHS
                and tuple(f["metrics"]) == METRICS
            )
            for k in PANELS_ALL[part]:
                data = list(report(k, f[k]))
                for row in data:
                    if row["step"] == 0:
                        old = [
                            r
                            for r in reference
                            if r["part"] == k
                            and r["subset"] == row["subset"]
                            and r["rule"] == "union"
                        ]
                        check(
                            len(old) == 1
                            and int(old[0]["screen" + str(row["width"])]) == row["count"]
                        )
                stats += data
    name = "kapok_grid"
    if act == "export":
        write(name, stats)
    check(table(name) == [{k: str(v) for k, v in row.items()} for row in stats])
    print("verified", len(stats), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
