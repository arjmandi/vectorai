"""Choose thresholds on one design archive. Output includes all family minima and failures."""

import json
from time import perf_counter

import numpy as np

from src.beacon import require
from src.beacon_field import PRICES
from src.beacon_panel import development
from src.beacon_stats import QUALITY
from src.chime_fit import Observation, positions
from src.data import OUT
from src.opportunity_net import distribution
from src.tilt import (
    ANCHOR,
    CLOCKS,
    FAMILIES,
    FEES,
    GATES,
    GOALS,
    PREMIUMS,
    SLOPES,
    Inputs,
    Policy,
    access,
    family,
)
from src.tilt_grid import events, preference
from src.velocity_store import check_seals
from src.verdict_grade import Answers

from .beacon_select import frozen
from .chime_fit import recover
from .common import write
from .value_read import models

PATH = OUT / "tilt-settings.json"


def model(y, estimator, classifier, forecasters):
    return Inputs(
        Observation(y, {}, classifier), estimator(y), distribution(forecasters, y, 8).verify()
    )


def grid(x, raw, book):
    counts = []
    minima = []
    t = perf_counter()
    for clock in CLOCKS:
        prob = x.view.chance(clock, "direct", *positions(x.y), raw.reshape(-1, 7)).reshape(-1, 8)
        for u, v in PREMIUMS:
            entries = events(book, x.y, raw, x, prob, clock, u, v)
            for gate in GATES:
                risk = x.risk(gate, clock, u, v)
                trials = entries.metrics(risk, FEES[:1] if gate == "start" else FEES)
                for offset in (True, False):
                    args = dict(clock=clock, u=u, v=v, gate=gate, offset=offset)
                    result, choices = trials.select(offset, gate == "start")
                    counts.append(dict(**args, events=len(entries.values), **result))
                    minima.extend(dict(**args, **r) for r in choices)
            print(clock, u, v, len(entries.values), round(perf_counter() - t, 3), flush=True)
    return counts, minima


def winners(minima):
    for clock, gate, offset in FAMILIES:
        name = family(clock, gate, offset)
        pool = [
            r
            for r in minima
            if r["gate"] == gate
            and r["offset"] == offset
            and ((clock == "old" and (r["clock"], r["u"], r["v"]) == ANCHOR) or clock == r["clock"])
        ]
        require(
            len(pool) == len(GOALS) * (1 if clock == "old" else len(PREMIUMS)), "Incomplete search"
        )
        for tag in GOALS:
            row = min((r for r in pool if r["tag"] == tag), key=preference)
            missing = not row["met"] and tag in ("guard", "point", "tokens")
            if missing:
                row = dict(row)
                for col in ("worst", "margin", *QUALITY, *("abs_" + k for k in QUALITY)):
                    row[col] = 0.0
                row.update(start=0, step=0, tilt=0, reads=8.0, tokens=-1.0)
            yield dict(
                family=name,
                fallback=int(missing),
                opening=FEES[row["start"]],
                fee=PRICES[row["step"]],
                bonus=SLOPES[row["tilt"]],
                **row,
            )


def policy(row):
    return Policy(**{k: row[k] for k in Policy.__dataclass_fields__}).checked()


def check(row, x, raw, book):
    r = policy(row)
    if row["fallback"]:
        a = access(x, r, raw, 8, np.broadcast_to(np.arange(8), (book.n, 8)))
        row["tokens"] = float(a.act.billed.mean())
    else:
        a = access(x, r, raw)
    marks = book.score(a.act.mask, a.code)
    for k in ("reads", "tokens"):
        require(row[k] == float(marks[k].mean()), "Different design work")
    for j, key in enumerate(QUALITY):
        sample = marks["source_delta" if j == 1 else "f1_delta"][book.flags[:, j]]
        require(
            abs(sample.mean() - row[key]) < 1e-13
            and abs(np.abs(sample).mean() - row["abs_" + key]) < 1e-13,
            "Different design grade",
        )


def main():
    check_seals(
        "TILT-PLAN",
        "TILT-SELECT-CODE",
        "VERDICT-SELECT-CODE",
        "BEACON-FIT",
        "CHIME-FIT",
        "VALUE_MODELS",
        "VALUE_SELECTION",
    )
    data = development("check")
    y, raw = data[:2]
    book = Answers.make(*data)
    require(book.n == 3072, "Changed selection set")
    x = model(y, frozen(), recover(), models("8-4694"))
    counts, table = grid(x, raw, book)
    selected = list(winners(table))
    for row in selected:
        check(row, x, raw, book)
    require(len(selected) == 180, "Missing comparison")
    write("tilt_sweep", counts)
    write("tilt_partials", table)
    write("tilt_selection", selected)
    PATH.write_text(json.dumps(selected, indent=2, sort_keys=True) + "\n")
    print(
        "verified",
        len(selected),
        "sequential policies at",
        sum(t["points"] for t in counts),
        "prices including repeated controls",
        flush=True,
    )


if __name__ == "__main__":
    main()
