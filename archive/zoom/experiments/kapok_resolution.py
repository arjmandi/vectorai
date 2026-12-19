"""Reference-free limits of the integer sampling mesh on every candidate address."""

import sys

import numpy as np

from src.chervil import stream
from src.guten import WIDTHS, check
from src.kapok import SIZES
from src.kapok_bank import stream as banks
from src.kapok_response import interior, starts
from src.sumac_data import table
from src.velocity_store import check_seals

from .common import write


def rows(part):
    records = []
    for p, b in zip(stream(part), banks(part), strict=True):
        outer = interior(b, p)
        for k in (0, 1, 2):
            use = b.counts > 0 if k == 0 else b.counts == 1 if k == 1 else b.counts > 1
            raw = outer[use]
            cost = b.cost[use]
            a, z = starts(raw, 1)
            low, high = starts(raw, 16)
            dense = z - a
            mesh = high - low
            value = 16 * mesh
            w = np.asarray(WIDTHS)
            primary = cost[:, None] <= w
            # Directly count grid multiples in the interval, without inverse midpoint rounding.
            expect = (w + 1 - (raw[:, 1] - raw[:, 0])[:, None]).clip(min=0)
            sparse = (raw[:, 0, None] // 16 - (raw[:, 1, None] - w - 1) // 16).clip(min=0)
            check(np.array_equal(dense, expect) and np.array_equal(mesh, sparse))
            check((np.abs(value - dense) < 16).all() and (primary >= (dense > 0)).all())
            ok = dense > 0
            disappears = (mesh == 0) & ok
            stats = [
                np.full(len(w), len(cost)),
                primary.sum(0),
                ok.sum(0),
                disappears.sum(0),
                disappears.any(0),
                ((mesh > 0) & ok).any(0),
                ((dense > 0) & (value != dense)).sum(0),
                (value < dense).sum(0),
                (value > dense).sum(0),
                dense.sum(0),
                mesh.sum(0),
                np.abs(value - dense).sum(0),
                np.abs(value - dense).max(0, initial=0),
            ]
            records.append(np.stack(stats))
        if (len(records) // 3) % 2000 == 0:
            print(part, len(records) // 3, flush=True)
    check(len(records) == 3 * SIZES[part])
    arr = np.stack(records).reshape(SIZES[part], 3, -1, len(WIDTHS))
    total = arr.sum(0)
    total[:, -1] = arr[:, :, -1].max(0)
    keys = (
        "distinct",
        "three_runs",
        "one_run",
        "lost",
        "pages_lost_any",
        "pages_retained_any",
        "changed",
        "undershoot",
        "overshoot",
        "placements",
        "grid_points",
        "absolute_error",
        "max_error",
    )
    for t, tag in enumerate(("all", "single", "list")):
        for i, width in enumerate(WIDTHS):
            sample = dict(zip(keys, map(int, total[t, :, i]), strict=True))
            check(
                sample["max_error"] <= 15
                and sample["changed"] == sample["undershoot"] + sample["overshoot"]
            )
            yield dict(
                part=part,
                kind=tag,
                n=SIZES[part],
                width=width,
                step=16,
                **sample,
                missed=100 * sample["lost"] / max(1, sample["one_run"]),
                mean_error=sample["absolute_error"] / max(1, width * sample["one_run"]),
            )


def run(act):
    check(act in ("export", "verify"))
    check_seals("KAPOK-RESPONSE-PLAN", "KAPOK-RESPONSE", "KAPOK-RESOLUTION-CODE")
    if act == "verify":
        check_seals("KAPOK-RESOLUTION")
    v = [row for part in SIZES for row in rows(part)]
    if act == "export":
        write("kapok_resolution", v)
    check(table("kapok_resolution") == [{k: str(x) for k, x in d.items()} for d in v])
    print("verified", len(v), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
