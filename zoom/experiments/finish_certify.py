"""Independent exact-integer audit for every offered compact plan."""

import json
import sys
from time import perf_counter as clock

import pandas as pd

from src.finish_certificate import Enclosure, candidate_points

from .common import write
from .finish_pages import Edition
from .finish_read import TEST
from .finish_select import STEPS, TOL, WINNERS, development, objective, targets
from .hop_data import titles
from .turn_inputs import answers
from .volume_data import gold


def audit(field, menu, limit):
    start = clock()
    t = menu.optimize(field, limit, STEPS, TOL)
    duration = clock() - start
    since = clock()
    e = Enclosure(field)
    points = candidate_points(t)
    first = e.verify(t.prices, t.selected[-1], limit, points[:1])
    first_time = clock() - since
    middle = clock()
    last = first
    if not first.exact:
        alt = e.verify(t.prices, t.selected[-1], limit, points[1:])
        if alt.rival < first.rival:
            last = alt
    elapsed = clock() - middle
    row = t.stats[-1]
    if not (last.lower / last.unit - 1.0e-9 <= row[1] <= last.upper / last.unit + 1.0e-9):
        raise ArithmeticError("Native score outside the integer audit")
    return t.reading(), dict(
        limit=limit,
        words=int(row[4]),
        steps=len(t.stats),
        solve=duration,
        first_exact=int(first.exact),
        first_clear=int(first.within()),
        exact=int(last.exact),
        clear=int(last.within()),
        seconds=first_time + elapsed,
        extra=elapsed,
        lower=last.lower,
        upper=last.upper,
        rival=last.rival,
        full=last.full,
        bits=40,
        bound=last.error / max(1, last.full),
        computed=(row[2] - row[1]) / max(1e-20, row[3]),
        stopped=int(row[2] - row[1] <= TOL * row[3]),
    )


def run(stage):
    if stage not in ("val", "pilot", "test"):
        raise ValueError("Choose val, pilot, or test")
    config = json.loads(WINNERS.read_bytes())["field"]
    refs = answers() if stage == "val" else None
    data = []
    for j in titles("val") if stage == "val" else [16] if stage == "pilot" else TEST:
        b = Edition(j, device=stage == "test")
        y = gold(j) if stage == "val" else None
        for i, levels in development(b) if stage == "val" else b.requests:
            if stage == "val":
                q, a, sites = targets(b.x, y, i, refs)
                if not (a and a.strip() and all(sites)):
                    continue
            p = b.prepare(i, levels)
            f = objective(b, i, b.positions(i, p.keys), config)
            old = None
            for limit in (256, 512):
                c = p.menu(config["kind"], config["whole"], old, budget=limit)
                flags, info = audit(f, c, limit)
                assert p.verify(flags, limit, old) == info["words"]
                data.append(dict(book=j, item=j * 100000 + i, **info))
                old = flags
        print(j, len(data), flush=True)
    tag = "finish_certify_" + stage
    x = pd.DataFrame(data)
    assert len(x) == {"val": 1366, "pilot": 16, "test": 2732}[stage]
    write(tag + "_items", data)
    records = []
    for b, g in x.groupby("limit"):
        row = dict(
            cap=b,
            n=len(g),
            exact=g.exact.sum(),
            within=g.clear.sum(),
            first=g.first_exact.sum(),
            stopped=g.stopped.sum(),
            unchecked=int((g.stopped > g.clear).sum()),
            mean=g["bound"].mean(),
            peak=g["bound"].max(),
            p95=g["bound"].quantile(0.95),
            steps=g.steps.mean(),
            solve=g.solve.sum(),
            seconds=g.seconds.sum(),
            extra=g.extra.sum(),
            worst=g.loc[g["bound"].idxmax(), "item"],
        )
        records.append(row)
    write(tag, records)
    print(pd.DataFrame(records).round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
