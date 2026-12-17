"""Verify the resolution guarantee at every possible display of one trained profile."""

import sys

import numpy as np

from src.guten import WIDTHS, check
from src.guten_features import SOURCES, feature_rows
from src.guten_profiles import credit, profile
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .guten_capture import load
from .guten_data import catalog
from .guten_enroll import stored, target_file
from .reader_replay import compare, records

SIZES = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024)


def sample():
    rows = records("guten_learning")
    offsets = {k: [] for k in ("initial", "all")}
    for meta, row in zip(catalog("train"), rows, strict=True):
        check(row["book"] == meta["book"] and digest(target_file(meta)) == row["sha"])
        truth = stored(meta)
        _, data = load(meta)
        for k in offsets:
            check(k in SOURCES)
            f = feature_rows(data, k)
            active, pos, _ = truth.events(data, f.anchor)
            offsets[k].append(pos[active])
    return {k: np.concatenate(v) for k, v in offsets.items()}


def metric(kind, original):
    full = profile(original, method="raw")
    a, b = np.min(original[:, 0]) - max(WIDTHS) - 1, np.max(original[:, 1]) + 1
    x = np.arange(a, b + 1)
    target = [credit(full, x, w) for w in WIDTHS]
    rebuilt = profile(original)
    check(rebuilt.total == full.total and len(rebuilt.spans) <= len(full.spans))
    methods = [("raw", 0, full), ("rebuild", 0, rebuilt)] + [
        ("compact", k, profile(original, k=k, method="compact")) for k in SIZES
    ]
    for name, k, candidate in methods:
        scale = k or 1
        check(not k or len(candidate.spans) <= len(WIDTHS) * k)
        check(candidate.total == full.total * scale)
        for w, goal in zip(WIDTHS, target, strict=True):
            current = credit(candidate, x, w)
            delta = np.abs(current - scale * goal)
            worst = delta.max() / candidate.total
            decline = (goal.max() - goal[np.argmax(current)]) / full.total
            check(worst <= candidate.bound + 1e-14 and decline <= 2 * worst + 1e-14)
            if not k:
                check(not delta.any())
            yield dict(
                source=kind,
                method=name,
                k=k,
                width=w,
                points=len(x),
                instances=len(original),
                raw=len(full.spans),
                kept=len(candidate.spans),
                mass=candidate.amount.sum() / candidate.total,
                bytes=candidate.amount.nbytes + candidate.spans.nbytes + 8,
                disagree=int((delta > 0).sum()),
                max_error=worst,
                bound=candidate.bound,
                theory=1 / k if k else 0,
                true_start=int(x[np.argmax(goal)]),
                chosen=int(x[np.argmax(current)]),
                best=goal.max() / full.total,
                regret=decline,
            )


def summarize(export):
    check_seals("GUTEN-PROFILES", "GUTEN-SUBJECT", "GUTEN-LEARNING", "GUTEN-RESOLUTION")
    table = []
    for name, s in sample().items():
        table.extend(metric(name, s))
    tag = "guten_resolution"
    if export:
        write(tag, table)
    print(tag, compare(records(tag), table), "rows", sum(int(x["points"]) for x in table), "values")
    for x in table:
        if x["width"] == 48 and x["k"] in (0, 4, 16, 64, 256):
            print(x["source"], x["method"], x["k"], x["raw"], x["kept"], x["max_error"], x["bound"])


if __name__ == "__main__":
    check(sys.argv[1:] in (["export"], ["verify"]))
    summarize(sys.argv[1] == "export")
