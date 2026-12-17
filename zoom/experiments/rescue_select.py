"""Lock the terminal update and the two earlier roles of the cheap locator."""

import json
from time import perf_counter

import numpy as np

from src.beacon import require, strength
from src.beacon_panel import development
from src.beacon_stats import QUALITY
from src.chime_fit import positions
from src.data import OUT
from src.overtake import BONUS, FEES, PREMIUMS, PRICES
from src.overtake_grid import Grid, Paths
from src.rescue_policy import FAMILIES, TAGS, Search, added, label, plan, rule_for, winners
from src.tilt import weights
from src.tilt_grid import SCALE, grades, preference
from src.velocity_store import check_seals
from src.verdict_grade import Answers

from .common import write
from .nearby_data import subset
from .overtake_select import law
from .rescue_estimate import initial, prepare
from .scout_select import features

PATH = OUT / "rescue-settings.json"


def options(table):
    counts, rows = table.select(True, False)
    guarded, plain, _, cap, _ = rows
    f = table.data.reshape(-1, 10)
    norm = SCALE * table.counts
    ok = (1000 * f[:, 2:6] >= np.array([-6, -5, 14, 50]) * norm).all(1)
    counts["buffer_pass"] = int(ok.sum())
    counts["buffer_cheap"] = int((ok & (f[:, 0] <= table.counts[0])).sum())
    safe = dict(plain, tag="buffer", met=int(ok.any()))
    if ok.any():
        ids = np.flatnonzero(ok)
        for value in (f[:, 0], f[:, 1], -(f[:, 2:6] / norm).min(1), -f[:, 2]):
            ids = ids[value[ids] == value[ids].min()]
            if len(ids) == 1:
                break
        j = ids[0]
        a, b, _ = np.unravel_index(j, table.data.shape[:3])
        diff = f[j, 2:6] / norm
        ab = f[j, 6:] / norm
        safe.update(
            start=int(a),
            step=int(b),
            reads=float(f[j, 0] / table.counts[0]),
            tokens=float(f[j, 1] / table.counts[0]),
            worst=float(diff.min()),
            margin=float((diff - 0.25 * ab).min()),
        )
        for k, r, s in zip(QUALITY, diff, ab, strict=True):
            safe[k], safe["abs_" + k] = float(r), float(s)
    return counts, [safe, guarded, plain, cap]


def prefer(row):
    return preference(dict(row, tag="point")) if row["tag"] == "buffer" else preference(row)


def redirected(path, vote, values, addition):
    if not vote:
        return path
    return Grid(path.order, winners(values + addition, path.order), path.bids)


def select(reader, raw, book, add, mode, before, after, vote):
    z = grades(book)
    paths = Paths(reader, raw)
    base = strength(reader.y, raw)
    scans = []
    partials = []
    for u, v in PREMIUMS:
        w = weights(reader.locator, u, v)
        risk = reader.start(w, "shortfall")
        for t, bonus in enumerate(BONUS):
            raw_path = paths.get(mode, u, v, t)
            grid = redirected(raw_path, vote, base + bonus * np.log(w), add)
            counts, rows = options(grid.events(book, reader.pointer, z).metrics(risk))
            category = dict(
                view="field",
                rule=mode,
                reason="shortfall",
                before=before,
                after_time=after,
                vote=vote,
                u=u,
                v=v,
                tilt=t,
            )
            scans.append(dict(**category, **counts))
            for r in rows:
                partials.append({**r, **category})
    best = []
    for tag in TAGS:
        pool = [r for r in partials if r["tag"] == tag]
        require(len(pool) == 40, "Bad grid")
        row = min(pool, key=prefer).copy()
        if not row["met"]:
            row.update(
                start=0,
                step=0,
                tilt=0,
                reads=8.0,
                tokens=float(book.fees.sum(1).mean()),
                worst=0.0,
                margin=0.0,
            )
            for k in QUALITY:
                row[k] = row["abs_" + k] = 0.0
        row.update(
            name=label(mode, before, after, vote, tag),
            fallback=int(not row["met"]),
            price=PRICES[row["step"]],
            opening=FEES[row["start"]],
            bonus=BONUS[row["tilt"]],
        )
        rule = rule_for(row)
        actual = reader.replay(raw, rule, 8 if row["fallback"] else None)
        if not row["fallback"]:
            w = weights(reader.locator, rule.u, rule.v)
            grid = redirected(
                paths.get(mode, rule.u, rule.v, rule.tilt),
                vote,
                base + row["bonus"] * np.log(w),
                add,
            )
            m, j, h = grid.simulate(
                reader.pointer, reader.start(w, "shortfall"), row["opening"], row["price"]
            )
            require(
                np.array_equal(m, actual.act.mask)
                and np.array_equal(j, actual.code)
                and np.array_equal(h, actual.act.trace),
                "Sequential path changed",
            )
        result = book.score(actual.act.mask, actual.code)
        require(all(result[k].mean() == row[k] for k in ("reads", "tokens")), "Different charge")
        for pos, k in enumerate(QUALITY):
            diff = result["source_delta" if pos == 1 else "f1_delta"][book.flags[:, pos]]
            require(
                abs(row[k] - diff.mean()) < 1e-13
                and abs(row["abs_" + k] - np.abs(diff).mean()) < 1e-13,
                "Different outcomes",
            )
        best.append(row)
    return best, scans


def main():
    check_seals(
        "RESCUE-PLAN",
        "RESCUE-FIT",
        "RESCUE-FIT-CODE",
        "RESCUE-SELECT-CODE",
        "SCOUT-SELECT-CODE",
        "GATHER-MODELS",
    )
    data = development("check")
    y, raw = data[:2]
    book = Answers.make(*data)
    inputs = initial(y, subset("check", y), features("check", y))
    addition = added(inputs[1].after(*positions(y), raw.reshape(-1, 7))).reshape(-1, 8)
    values = law()
    settings = []
    scans = []
    t = perf_counter()
    for r, a, b, c in FAMILIES:
        reader = Search(prepare(inputs, a, b), values)
        best, count = select(reader, raw, book, addition, r, a, b, c)
        settings.extend(best)
        scans.extend(count)
        print(r, a, b, c, best[0]["reads"], round(perf_counter() - t, 3), flush=True)
    plan(settings)
    require(sum(v["points"] for v in scans) == 7992000, "Incorrect number of decisions")
    PATH.write_text(json.dumps(settings, indent=2, sort_keys=True) + "\n")
    write("rescue_selection", settings)
    write("rescue_sweep", scans)
    print("verified", len(settings), "settings", flush=True)


if __name__ == "__main__":
    main()
