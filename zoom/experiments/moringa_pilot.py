"""Check complete predicted utilities, conservation, and costs on unmarked fitting questions."""

import hashlib
import sys
import time
from itertools import islice

import numpy as np

from src.caraway_scope import Scope
from src.chervil import stream
from src.guten import check
from src.kapok_bank import stream as banks
from src.kapok_inputs import stored
from src.kapok_learn import models, stages
from src.moringa import METHODS, SCALE, Solver, audit_mass, distribution, masses
from src.oregano_place import audit, pin
from src.sumac_data import table
from src.velocity_store import check_seals

from .common import write

TRIALS = tuple((k, r) for k in METHODS for r in ((1,) if k in ("ends", "outer") else (1, 5, 9, 17)))


def measurement(p, b, logits):
    j = logits.argmax()
    calc = Solver.make(p, b, j)
    prob, out = distribution(logits)
    mass = masses(prob)
    guard = Scope.make(p.bits, "wide")
    fixed = pin(guard, b.unit(j))
    error = float(np.abs(prob - mass / SCALE).sum() / 2)
    rows = []
    previous = {}
    for k, r in TRIALS:
        t = time.perf_counter()
        v = calc.solve(mass, k, r)
        elapsed = time.perf_counter() - t
        if k in previous:
            before = previous[k]
            s = len(before.path)
            check(
                np.array_equal(before.path, v.path[:s]) and np.array_equal(before.free, v.free[:s])
            )
            check(
                np.array_equal(before.history[:, :6], v.history[:s, :6])
                and np.array_equal(before.history[:, 7:], v.history[:s, 7:])
            )
        previous[k] = v
        x = np.concatenate([v.baseline, v.path, v.free], axis=0)
        nested = np.arange(len(x)) < len(x) - len(v.free)
        audit(x, p.ids, guard, nested, [(fixed, np.arange(len(x)))])
        numeric = audit_mass(v.path, calc.units, mass)
        check(np.array_equal(numeric, v.history[:, :3]))
        check((np.array_equal(v.cost, b.cost) if not fixed else (v.cost >= b.cost).all()))
        z = np.flatnonzero(v.gap == 0)
        stop = int(z[0] + 1) if len(z) else r
        q = v.history
        rows.append(
            (
                np.r_[
                    v.score[-1],
                    q[-1, 3],
                    v.gap[-1],
                    v.score[-1] - v.score[0],
                    v.gap[0] - v.gap[-1],
                    v.gap[-1] == 0,
                    stop,
                    q[-1, 5],
                    q[stop - 1, 5],
                    q[:, 6].sum(),
                    len(fixed) > 0,
                    v.score[-1] > v.score[0],
                    error,
                    out,
                ],
                elapsed,
                v.path[-1].tobytes() + v.history.tobytes(),
            )
        )
    return rows


def results(n=128):
    model = models()["complete", "evidence"]
    d = next(stored("fit"))
    logits = stages(d, model, "evidence")[:, -1]
    chunks = []
    clock = []
    m = [hashlib.sha256() for _ in TRIALS]
    start = time.perf_counter()
    for i, (p, b) in enumerate(islice(zip(stream("fit"), banks("fit"), strict=True), n)):
        a, z = d.ptr[i : i + 2]
        check(
            np.array_equal(d.support[a:z], b.support)
            and np.array_equal(d.column("earliest")[a:z], b.words[:, 0, 0])
        )
        v, t, digests = zip(*measurement(p, b, logits[a:z]), strict=True)
        for h, msg in zip(m, digests, strict=True):
            h.update(msg)
        chunks.append(np.stack(v))
        clock.append(t)
        if (i + 1) % 16 == 0:
            print("pilot", i + 1, round(time.perf_counter() - start, 2), flush=True)
    check(len(chunks) == n)
    data = np.stack(chunks)
    seconds = np.array(clock).sum(0)
    rows = []
    for j, (k, r) in enumerate(TRIALS):
        (
            a,
            b,
            g,
            added,
            closed,
            exact,
            stop,
            calls,
            stop_calls,
            moved,
            pinned,
            better,
            rounding,
            out,
        ) = data[:, j].sum(0)
        rows.append(
            dict(
                rule=k,
                steps=r,
                n=n,
                certified=int(exact),
                pinned=int(pinned),
                better=int(better),
                lower=a / (n * SCALE),
                upper=b / (n * SCALE),
                gap=g / (n * SCALE),
                worst=float(data[:, j, 2].max() / SCALE),
                improvement=added / (n * SCALE),
                tightened=closed / (n * SCALE),
                until_equal=stop / n,
                calls=int(calls),
                stop_calls=int(stop_calls),
                moved=moved / (n * SCALE),
                tv=rounding / n,
                outside=out / n,
                sha=m[j].hexdigest(),
                seconds=seconds[j],
            )
        )
    return rows


def choose(rows):
    exact = [d for d in rows if d["rule"] == "cross"]
    check([int(d["steps"]) for d in exact] == [1, 5, 9, 17])
    return next(
        int(d["steps"])
        for d in exact[1:]
        if float(d["gap"]) <= float(exact[-1]["gap"]) + 0.001
        and int(d["certified"]) >= int(exact[-1]["certified"]) - 5
    )


def run(act):
    check(act in ("export", "verify"))
    check_seals(
        "MORINGA-PLAN",
        "MORINGA-SOLVE-PLAN",
        "MORINGA-CORE",
        "MORINGA-PILOT-PLAN",
        "MORINGA-PILOT-CODE",
        "KAPOK-MODELS",
    )
    if act == "verify":
        check_seals("MORINGA-PILOT")
    rows = results()
    if act == "export":
        write("moringa_pilot", rows)
    prior = table("moringa_pilot")
    for a, b in zip(prior, rows, strict=True):
        check(all(str(v) == a[k] for k, v in b.items() if k != "seconds"))
    check(choose(rows) == choose(prior))
    print("verified", len(rows), choose(rows), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
