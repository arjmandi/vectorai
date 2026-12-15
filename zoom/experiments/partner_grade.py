"""Grade the fixed partner policies and compare log likelihood with actual displays."""

import json

import numpy as np
from scipy.stats import binom, poisson

from src.checklist_grade import resample
from src.partner_basis import MODELS
from src.partner_menu import rules
from src.transfer_display import NAMES

from .common import write
from .partner_select import CHOICE, replay

RATES = {
    "coverage": ("views", "cases", 3),
    "hit": ("hits", "cases", 1),
    "empty": ("empty", "cases", 1),
    "small": ("small", "cases", 1),
    "medium": ("medium", "cases", 1),
    "large": ("large", "cases", 1),
    "two": ("two_complete", "two", 3),
    "many": ("multiple_complete", "multiple", 3),
    "words": ("words", "cases", 3),
}


def contrast(control, metric, before, after, primary):
    difference = after - before
    valid = difference[1:][np.isfinite(difference[1:])]
    q = 0.025 / 6 if primary else 0.025
    low, high, lo, hi = np.quantile(valid, [q, 1 - q, 0.025, 0.975])
    return dict(
        control=control,
        metric=metric,
        primary=primary,
        estimate=after[0],
        base=before[0],
        change=difference[0],
        low=low,
        high=high,
        nominal_lo=lo,
        nominal_hi=hi,
        samples=len(valid),
    )


def comparison(records, scores, lock):
    weights = resample(records.doc.nunique(), 15123)
    selected = lock["selected"]
    main = selected["flow"]
    order = list(
        dict.fromkeys(
            [*NAMES, *selected.values(), lock["aligned"], *[f"{name}_0_0" for name in MODELS]]
        )
    )
    primary = [
        ("fixed", "coverage"),
        ("fixed", "hit"),
        ("protected", "coverage"),
        (lock["other"], "coverage"),
        (lock["aligned"], "coverage"),
    ]

    def draws(name):
        x = records[records.method == name].drop(columns="method").set_index("doc").sort_index()
        if not np.array_equal(x.index, np.arange(weights.shape[1])):
            raise ValueError("Missing or repeated document")
        sums = {k: weights @ v for k, v in x.items()}
        return {key: sums[num] / (sums[den] * scale) for key, (num, den, scale) in RATES.items()}

    active = draws(main)
    rows = []
    for name in order:
        if name == main:
            continue
        alt = draws(name)
        for k in RATES:
            count = primary.count((name, k))
            for _ in range(max(count, 1)):
                rows.append(contrast(name, k, alt[k], active[k], count > 0))
    keep = scores.loc[scores.supported == 1]
    numeric = (
        keep.groupby("doc")[list(MODELS)].sum().reindex(np.arange(weights.shape[1]), fill_value=0)
    )
    denom = weights @ keep.groupby("doc").size().reindex(numeric.index, fill_value=0)
    log = {key: (weights @ col) / denom for key, col in numeric.items()}
    for name in MODELS:
        if name != "flow":
            rows.append(contrast(name, "log", log[name], log["flow"], name == "matched"))
    return rows


def clocks():
    for r in [2, 3, 4]:
        for time in (1, 2, 4, 8, 16):
            exact = np.r_[poisson.pmf(np.arange(r), time), poisson.sf(r - 1, time)]
            for per_unit in (1, 2, 4, 8, 16, 64, 256):
                n = time * per_unit
                euler = np.r_[
                    binom.pmf(np.arange(r), n, 1 / per_unit), binom.sf(r - 1, n, 1 / per_unit)
                ]
                yield dict(
                    size=r,
                    time=time,
                    per_unit=per_unit,
                    steps=n,
                    arrived=exact[-1],
                    approx=euler[-1],
                    error=0.5 * np.abs(exact - euler).sum(),
                    missing=1 - exact[-1],
                    approx_missing=1 - euler[-1],
                )


def main():
    lock = json.loads(CHOICE.read_text())
    menu = rules()
    used = set(lock["selected"].values()) | {lock["aligned"]} | {f"{n}_0_0" for n in MODELS}
    options = {k: v for k, v in menu.items() if k in used}
    _, records, scores = replay("test", options)
    rows = comparison(records, scores, lock)
    if sum(r["primary"] for r in rows) != 6:
        raise ValueError("Incorrect comparison family")
    write("partners_effects", rows)
    write("partners_clock", list(clocks()))
    for r in rows:
        if r["primary"]:
            print(*(r[k] for k in ("control", "metric", "change", "low", "high")), flush=True)


if __name__ == "__main__":
    main()
