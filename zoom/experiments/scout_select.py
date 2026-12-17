"""Lock every selected reader after two independent design implementations agree."""

import json
from hashlib import sha256
from time import perf_counter

import numpy as np

from src.beacon import require
from src.beacon_panel import development
from src.beacon_record import PANELS as ORIGINAL
from src.beacon_stats import QUALITY
from src.data import CACHE, OUT
from src.gather import lexical
from src.gather_model import HOME
from src.overtake import BONUS, FEES, GOALS, PREMIUMS, PRICES, Reader
from src.overtake_grid import Paths
from src.scout import ORDERED, READY, decision, plan
from src.tilt import weights
from src.tilt_grid import grades, preference
from src.velocity_store import check_seals
from src.verdict_grade import Answers

from .common import write
from .gather_grade import access, fetch
from .nearby_data import subset
from .overtake_select import law
from .reader_replay import records

PATH = OUT / "scout-settings.json"


def features(panel, y):
    if panel in ORIGINAL:
        row = next(v for v in records("scout_prepare") if v["panel"] == panel)
        with np.load(CACHE / "scout" / (panel + ".npz"), allow_pickle=False) as t:
            x = t["maps"]
        stamp = row["content"]
    else:
        row = next(v for v in fetch("timing") if v["panel"] == panel)
        x = np.load(HOME / ("tokens-" + panel + ".npy"), allow_pickle=False)
        stamp = row["record"]
    require(
        x.shape == (len(y["question"]), 8, 75) and sha256(x.tobytes()).hexdigest() == stamp,
        "Changed features",
    )
    return x


def grid(view, banks, book):
    table = []
    scans = []
    z = grades(book)
    reader = banks.reader
    families = [t for t in READY if t[0] == view]
    for v0, mode, reason in families:
        for u, v in PREMIUMS:
            risk = reader.start(weights(reader.locator, u, v), reason)
            for tilt in range(len(BONUS)):
                path = banks.get(mode, u, v, tilt)
                stats = path.events(book, reader.pointer, z)
                counts, rows = stats.metrics(risk).select(True, False)
                label = dict(view=v0, rule=mode, reason=reason, u=u, v=v, tilt=tilt)
                scans.append(dict(**label, **counts))
                table.extend({**t, **label} for t in rows)
    return table, scans


def winners(entries, view):
    for a, b, c in READY:
        if a != view:
            continue
        for tag in GOALS:
            pool = [
                r
                for r in entries
                if r["view"] == view and r["rule"] == b and r["reason"] == c and r["tag"] == tag
            ]
            require(len(pool) == len(PREMIUMS) * len(BONUS), "Incorrect family size")
            best = min(pool, key=preference).copy()
            missing = not best["met"] and tag in ("guard", "point", "tokens")
            if missing:
                for k in ("worst", "margin", *QUALITY, *("abs_" + k for k in QUALITY)):
                    best[k] = 0.0
                best.update(reads=8.0, tokens=-1.0, start=0, step=0, tilt=0)
            yield dict(
                name="word_" + "_".join((a, b, c, tag)),
                fallback=int(missing),
                opening=FEES[best["start"]],
                price=PRICES[best["step"]],
                bonus=BONUS[best["tilt"]],
                **best,
            )


def check(row, paths, raw, book):
    rule = decision(row)
    if row["fallback"]:
        result = paths.reader.replay(raw, rule, 8)
        row["tokens"] = float(result.act.billed.mean())
    else:
        result = paths.check(raw, rule)
    out = book.score(result.act.mask, result.code)
    for k in ("reads", "tokens"):
        require(row[k] == float(out[k].mean()), "Different invoice")
    for j, key in enumerate(QUALITY):
        a = out["source_delta" if j == 1 else "f1_delta"][book.flags[:, j]]
        require(
            abs(a.mean() - row[key]) < 1e-13 and abs(np.abs(a).mean() - row["abs_" + key]) < 1e-13,
            "Different design outcome",
        )


def main():
    check_seals(
        "SCOUT-PLAN",
        "SCOUT-PREP",
        "SCOUT-INPUTS",
        "SCOUT-SELECT-CODE",
        "GATHER-GRADE",
        "GATHER-MODELS",
        "GATHER-CODE",
        "OVERTAKE-SELECT-CODE",
        "TILT-SELECT-CODE",
    )
    values = law()
    data = development("check")
    y, raw = data[:2]
    book = Answers.make(*data)
    require(book.n == 3072, "Changed design size")
    inputs = subset("check", y)
    partials = []
    summary = []
    settings = []
    matches = features("check", y)
    terms = lexical(y, inputs)
    for view in ORDERED:
        t = perf_counter()
        x = access(view).observe(y, inputs, matches, terms)
        paths = Paths(Reader(x, values), raw)
        entries, counts = grid(view, paths, book)
        partials.extend(entries)
        summary.extend(counts)
        for selected in winners(entries, view):
            check(selected, paths, raw, book)
            settings.append(selected)
        print(
            view,
            len(entries),
            sum(v["point_cheap"] for v in counts),
            round(perf_counter() - t, 3),
            flush=True,
        )
    plan(settings)
    require(sum(v["points"] for v in summary) == 3552000, "Grid size")
    write("scout_sweep", summary)
    write("scout_partials", partials)
    write("scout_selection", settings)
    PATH.write_text(json.dumps(settings, indent=2, sort_keys=True) + "\n")
    print(
        "verified",
        len(settings),
        "sequential policies at",
        sum(v["points"] for v in summary),
        "price and order settings including repeated controls",
        flush=True,
    )


if __name__ == "__main__":
    main()
