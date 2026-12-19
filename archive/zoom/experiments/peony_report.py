"""Interval estimates for attainable scores, using complete books, with no text."""

import sys

import numpy as np

from src.azalea_compare import DRAWS, SEED, weights
from src.guten import WIDTHS, check
from src.velocity_store import check_seals

from .common import write
from .rooted_data import tab

PATH_SCALE = (
    "primary_f1",
    "primary_hits",
    "free_f1",
    "free_hits",
    "free_hit_f1",
    "existing_f1",
    "existing_hits",
    "existing_hit_f1",
    "nested_f1",
    "nested_hits",
    "nested_hit_f1",
    "jointly_scored",
    "joint_or_primary",
    "stable_f1",
    "stable_or_primary",
    "stable_all_f1",
    "stable_all_or_primary",
)
SCORES = (
    ("free_f1", "nested_f1"),
    ("nested_f1", "existing_f1"),
    ("nested_f1", "primary_f1"),
    ("existing_f1", "primary_f1"),
    ("nested_f1", "nested_hit_f1"),
    ("free_f1", "free_hit_f1"),
    ("nested_hit_f1", "primary_f1"),
    ("stable_or_primary", "primary_f1"),
    ("stable_all_or_primary", "primary_f1"),
    ("joint_or_primary", "primary_f1"),
    ("free_hits", "nested_hits"),
    ("nested_hits", "existing_hits"),
    ("nested_hits", "primary_hits"),
    ("existing_hits", "primary_hits"),
)
AT_LEVEL = (
    ("f1_high", "primary_f1"),
    ("possible_nested", "primary_f1"),
    ("any_hit", "primary_hits"),
    ("possible_hit", "primary_hits"),
    ("f1_high", "f1_low"),
)
UNSCALED = ("paths", "registered", "nodes", "viable", "replies")
SKIP = ("book", "width", "n")


def summaries(rows, label, w):
    check(
        len(rows) == 60
        and len(set(t["book"] for t in rows)) == 60
        and all(int(t["n"]) == 30 for t in rows)
    )
    keys = [k for k in rows[0] if k not in SKIP]
    entries = {k: np.asarray([float(t[k]) for t in rows]) for k in keys}
    paired = SCORES if label == "path" else AT_LEVEL
    out = []
    for k, j in [(k, "") for k in keys] + list(paired):
        scale = 3 if label == "path" and k in PATH_SCALE else 1
        check(not j or scale == 1 or j in PATH_SCALE)
        units = "per_request" if k in UNSCALED else "points" if j else "percent"
        size = 1800 * scale
        counts = entries[k] - entries[j] if j else entries[k]
        factor = 1.0 if units == "per_request" else 100.0
        values = (w @ counts) * (factor / size)
        check(np.isclose(values[0], counts.sum() * factor / size, atol=1e-10))
        if j or units != "per_request":
            check(np.max(np.abs(values)) <= 100.0 + 1e-9)
        lo, hi, sim_lo, sim_hi = np.quantile(values[1:], [0.025, 0.975, 0.025 / 3, 1 - 0.025 / 3])
        out.append(
            dict(
                level=label,
                target=k,
                minus=j,
                units=units,
                n=size,
                total=counts.sum(),
                mean=values[0],
                lo=lo,
                hi=hi,
                three_lo=sim_lo,
                three_hi=sim_hi,
                draws=DRAWS,
                seed=SEED,
            )
        )
    return out


def main(action):
    check(action in ("export", "replay"))
    check_seals(
        "PEONY-PLAN",
        "PEONY-CORE",
        "PEONY-CHECK-CODE",
        "PEONY-COUNTS",
        "PEONY-REPORT-CODE",
        "FREESIA-GRADED",
        "AZALEA-REPORT-CODE",
    )
    paths = tab("peony_paths")
    levels = tab("peony_levels")
    w = weights(60)
    ordered = [t["book"] for t in paths]
    output = summaries(paths, "path", w)
    for width in WIDTHS:
        part = [t for t in levels if int(t["width"]) == width]
        check([t["book"] for t in part] == ordered)
        output += summaries(part, width, w)
    if action == "export":
        write("peony_summary", output)
    for record, r in zip(tab("peony_summary"), output, strict=True):
        check(record.keys() == r.keys())
        for key, v in r.items():
            if record[key] != str(v):
                check(
                    isinstance(v, (float, np.floating))
                    and np.isclose(float(record[key]), v, rtol=1e-10, atol=1e-10)
                )
    print("verified", action, len(output), len(ordered), DRAWS)


if __name__ == "__main__":
    main(sys.argv[1])
