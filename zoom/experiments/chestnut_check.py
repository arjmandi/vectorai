"""Independent scalar optimizers and explicit corner searches for one attention query."""

import sys
from itertools import product
from math import exp, sqrt

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from src.chestnut import Risk, Sites, sums
from src.pine_data import receipt
from src.rowan import check
from src.velocity_store import check_seals

from .common import write

SEED = 61217201
LEVELS = (1, 2, 4, 8, 16, 64, 256)
STEPS = (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 24)
ERRORS = (0, 0.1, 0.5, 1, 2, 8)


def groups():
    # Keep the deliberately chosen controls out of the random averages.
    for u, a, b, e in product((0.1, 0.5, 0.75, 0.9), (0.25, 1), (1, 4), ERRORS):
        yield "anchor", Risk(u, a, b, e), [3, 1, 2, 4]
    rng = np.random.default_rng(SEED)
    for i in range(1200):
        u = float(rng.uniform(0.0001, 0.9999))
        x, y = rng.uniform(-2, 2), rng.uniform(0.02, 3)
        n = int(rng.integers(2, 9))
        mass = rng.dirichlet(np.ones(n))
        counts = (rng.multinomial(2048 - n, mass) + 1).tolist()
        yield "random", Risk(u, exp(x - y), exp(x + y), ERRORS[i % 6]), counts


def control(r, w):
    # Optimize the two signed events in x without using derivatives or the formula for x.
    def event(x, k):
        high = r.u * r.b * x
        low = r.u * r.a * (1 - x)
        z = 1 - r.u + low + high
        err = r.e * (high + low) / z
        if k == 0:
            return err + high / z - w * x
        return err + w * (1 - x) - low / z

    out = []
    for i in (0, 1):
        m = minimize_scalar(
            lambda v, i=i: -event(v, i),
            bounds=(0.0, 1.0),
            method="bounded",
            options={"xatol": 1e-14},
        )
        check(m.success)
        out.append(max(-m.fun, event(0.0, i), event(1.0, i)))
    live = w + (r.e - 1) * r.u * r.b / (1 - r.u + r.u * r.b)
    return out[0] - out[1], max(*out, live)


def example(i, stage, r, counts, records):
    exact = r.finite()
    value = r.risk(exact)
    lo, hi = r.bracket
    root = brentq(lambda w: control(r, w)[0], 0.0, 1.0, xtol=1e-14)
    fast = r.bisect()
    root_diff = max(abs(root - exact), abs(fast - exact))
    check(root_diff < 1e-10)
    total = sum(counts)
    m = [r.u * c / total for c in counts]
    sites = Sites(sums(counts))
    check(sites.gap <= max(counts) / total + 1e-12)
    box = list(product((r.a, r.b), repeat=len(counts))) if r.a != r.b else [(r.a,) * len(counts)]
    row = dict(
        i=i,
        stage=stage,
        seed=SEED,
        u=r.u,
        a=r.a,
        b=r.b,
        e=r.e,
        sites=len(m),
        units=total,
        distinct=len(sites.menu),
        corners=len(box),
        gap=sites.gap,
        bound=sites.bound(r),
        root_diff=root_diff,
    )
    choices = dict(ignore=0.0, direct=r.u, center=r.share(sqrt(r.a * r.b)), optimum=exact)
    errors = dict(optimizer=0.0, attainer=0.0, lookup=0.0, restriction=0.0)
    for k, w in choices.items():
        worst = r.risk(w)
        check(worst >= value - 1e-12)
        _, indirect = control(r, w)
        attained = r.direct(w, *r.witness(w))
        restricted = max(r.direct(w, m, f) for f in box)
        looked = sites.risk(r, w)
        for key, x in (
            ("optimizer", abs(worst - indirect)),
            ("attainer", abs(worst - attained)),
            ("lookup", abs(looked - restricted)),
            ("restriction", worst - restricted),
        ):
            errors[key] = max(errors[key], x)
        check(-1e-12 <= worst - restricted <= sites.bound(r) + 1e-12)
        row[k + "_w"] = w
        row[k] = worst
        row[k + "_fixed"] = restricted
    for k in ("optimizer", "attainer", "lookup"):
        check(errors[k] < 1e-11)
    row.update(errors)
    for kind, settings in (("uniform", LEVELS), ("bisect", STEPS)):
        for n in settings:
            w = r.grid(n) if kind == "uniform" else r.bisect(n)
            dx = abs(w - exact)
            loss = r.risk(w) - value
            bound = (hi - lo) / (2 * n if kind == "uniform" else (2 << n))
            check(loss >= -1e-12 and loss <= bound + 1e-12)
            if kind == "bisect":
                check(dx <= bound + 1e-12)
            records.setdefault((stage, kind, n), []).append((dx, loss, bound))
    return row


def summarize(stage, e, rows):
    data = [r for r in rows if r["stage"] == stage and (e is None or r["e"] == e)]
    out = dict(
        stage=stage,
        e="all" if e is None else e,
        n=len(data),
        corners=sum(r["corners"] for r in data),
    )
    for k in ("ignore", "direct", "center", "optimum"):
        out[k] = np.mean([r[k] for r in data])
        out[k + "_ties"] = sum(abs(r[k] - r["optimum"]) <= 1e-10 for r in data)
        out[k + "_fixed"] = np.mean([r[k + "_fixed"] for r in data])
    out.update(
        up=sum(r["optimum_w"] > r["direct_w"] + 1e-10 for r in data),
        down=sum(r["optimum_w"] < r["direct_w"] - 1e-10 for r in data),
    )
    for k in ("root_diff", "optimizer", "attainer", "lookup", "restriction", "bound"):
        out[k] = max(r[k] for r in data)
    return out


def summary_steps(records):
    for (stage, kind, n), items in records.items():
        out = dict(stage=stage, method=kind, resolution=n, n=len(items))
        for k, x in zip(("distance", "loss", "upper"), np.array(items).T, strict=True):
            out[k] = np.mean(x)
            out["max_" + k] = np.max(x)
        yield out


def main(checking):
    check_seals("CHESTNUT-PLAN", "CHESTNUT-CORE", "CHESTNUT-CODE")
    records = {}
    rows = [example(j, *g, records) for j, g in enumerate(groups())]
    heads = [summarize(stage, e, rows) for stage in ("anchor", "random") for e in (None, *ERRORS)]
    for stem, items in (
        ("chestnut_summary", heads),
        ("chestnut_laws", rows),
        ("chestnut_steps", list(summary_steps(records))),
    ):
        if checking:
            check(receipt(stem) == [{k: str(v) for k, v in r.items()} for r in items])
        else:
            write(stem, items)
        print(stem, len(items), flush=True)


if __name__ == "__main__":
    main({"verify": True, "export": False}[sys.argv[1]])
