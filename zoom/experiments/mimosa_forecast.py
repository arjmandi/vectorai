"""Produce the ungraded answer distributions on development or on evaluation."""

import sys
from time import perf_counter as clock

from src.guten import check
from src.mimosa_compare import settings
from src.mimosa_forecast import ALL, feature_digest, predict, receipt
from src.mimosa_teach import PARTS
from src.sumac_data import table
from src.velocity_store import check_seals

from .mimosa_fit import lock, records, stored
from .mimosa_reader import commit


def options(part):
    check_seals(
        "MIMOSA-CHOICE-PLAN",
        "MIMOSA-CHOICE-CORE",
        "MIMOSA-FORECAST-CODE",
        "MIMOSA-FIT-RAW",
        "MIMOSA-FIT-ALIGNED",
    )
    check(part in ("val", "test"))
    if part == "val":
        return ALL
    check_seals("MIMOSA-VAL-CHOICE")
    return settings(table("mimosa_choice"))


def forecasts(part, menu):
    """No answer records are loaded by this generator."""
    weights = {s.name: stored(s.kind, s.mode, s.epoch) for s in menu}
    stats = {kind: stored(kind, "scales", 0) for kind in PARTS}
    start = clock()
    for i, (p, values) in enumerate(records(part)):
        for h, kind in enumerate(PARTS):
            y = p.inputs(values, h).normalize(stats[kind])
            features = feature_digest(y)
            for s in menu:
                if s.kind != kind:
                    continue
                logits = predict(y, weights[s.name], s)
                yield y, s, logits, features
        print(part, i + 1, p.id, len(menu), round(clock() - start, 3), flush=True)


def run(part, act):
    check(act in ("export", "verify"))
    lock(part)
    menu = options(part)
    name = "mimosa_" + part + "_forecast"
    if act == "verify":
        check_seals("MIMOSA-" + part.upper() + "-FORECAST")
    rows = []
    for y, s, logits, features in forecasts(part, menu):
        r, _ = receipt(y, s, logits, features)
        rows.append(r)
    check(len(rows) == (16 if part == "val" else 60) * len(menu))
    commit(name, rows, act)


if __name__ == "__main__":
    run(*sys.argv[1:])
