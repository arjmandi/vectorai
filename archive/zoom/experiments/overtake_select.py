"""Lock every selected reader after two independent design implementations agree."""

import json
from hashlib import sha256
from time import perf_counter

import numpy as np

from src.beacon import require
from src.beacon_panel import development
from src.beacon_stats import QUALITY
from src.data import OUT
from src.nearby import VIEWS
from src.overtake import BONUS, FAMILIES, FEES, GOALS, NAMES, PREMIUMS, PRICES, Policy, Reader, fit
from src.overtake_grid import Paths
from src.tilt import weights
from src.tilt_grid import grades, preference
from src.velocity_store import check_seals
from src.verdict_grade import Answers

from .common import write
from .nearby_compare import get
from .nearby_data import subset

PATH = OUT / "overtake-settings.json"


def law():
    _, raw, _, source, _ = development("tune")
    require(len(raw) == 3072, "Wrong fitting set")
    return fit(raw, source)


def info(values):
    return [
        dict(
            category=k,
            observations=len(x),
            digest=sha256(x.tobytes()).hexdigest(),
            mean=x.mean(),
            sd=x.std(),
            median=np.median(x),
        )
        for k, x in zip(("true", "false"), values, strict=True)
    ]


def grid(view, banks, book):
    table = []
    scans = []
    z = grades(book)
    reader = banks.reader
    families = [t for t in FAMILIES if t[0] == view]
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
    for a, b, c in FAMILIES:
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
                name="_".join((a, b, c, tag)),
                fallback=int(missing),
                opening=FEES[best["start"]],
                price=PRICES[best["step"]],
                bonus=BONUS[best["tilt"]],
                **best,
            )


def decision(entry):
    return Policy(**{k: entry[k] for k in Policy.__dataclass_fields__}).checked()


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
        "OVERTAKE-PLAN",
        "OVERTAKE-SELECT-CODE",
        "NEARBY-PLAN",
        "NEARBY-FIT-CODE",
        "NEARBY-FIT",
        "NEARBY-CHECK-CODE",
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
    for view in reversed(VIEWS):
        t = perf_counter()
        x = get(view).observe(y, inputs)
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
    require(tuple(t["name"] for t in settings) == NAMES, "Missing readers")
    write("overtake_scores", info(values))
    write("overtake_sweep", summary)
    write("overtake_partials", partials)
    write("overtake_selection", settings)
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
