"""Choose competitors separately in paired quality draws while holding both recorded clocks fixed."""

import numpy as np

from .guten import check
from .macadamia_time import PROGRAMS
from .macadamia_time_audit import COSTS
from .macadamia_time_grade import EIGHT, FIXED, FOCUS, NAMES, TOLERANCE, samples

POOLS = {
    "all": np.arange(len(PROGRAMS)) != FOCUS,
    "outside": np.array([t.family != "adaptive" for t in PROGRAMS]),
    "fixed": FIXED,
}
COSTS_BY_SETUP = {"outer": "outer_setup", "inner": "setup"}


def gate(values, targets, width, eps):
    check(values.ndim == 4 and values.shape[2] == 2 and targets.shape == (len(values), 2, 4))
    check(width in (2, 4) and eps in TOLERANCE)
    v = values[..., :width]
    t = targets[..., :width]
    valid = np.isfinite(t).all(axis=(1, 2))
    check(np.isfinite(v[valid]).all())
    passes = (v >= t[:, None] - eps - 1e-12).all(axis=(2, 3))
    check(not passes[~valid].any())
    return valid, passes


def choose(times, passes, pool):
    check(times.ndim == 1 and pool.shape == times.shape and pool.dtype == bool)
    check(passes.ndim == 2 and passes.shape[1] == len(times) and passes.dtype == bool)
    check((times > 0).all() and np.isfinite(times).all())
    costs = np.where(passes & pool, times[None, :], np.inf)
    leader = costs.argmin(1)
    defined = np.isfinite(costs.min(1))
    return np.where(defined, leader, -1)


def spread(x):
    check(x.ndim == 1 and np.isfinite(x).all())
    return list(map(float, np.quantile(x, [0.025, 0.5, 0.975]))) if len(x) else [""] * 3


def analyze(passes, valid, winner, price, setup, y, focus=FOCUS, names=NAMES):
    n = len(valid) - 1
    check(n > 0 and passes.shape == (n + 1, len(names)) and winner.shape == valid.shape)
    check(not ((winner == focus) | (winner >= len(names)) | (winner < -1)).any())
    defined = winner != -1
    check(not defined[~valid].any())
    # Undefined slots use a sentinel and never enter a conditional interval or pass.
    other = np.where(defined, price[winner], np.nan)
    speed = other / price[focus]
    delta = y[:, focus].mean(1) - y[np.arange(n + 1), winner].mean(1)
    ok = passes[:, focus]
    joint = ok & defined
    can = 0.5 * other >= setup
    check(0 < setup <= price[focus])
    check(not (joint & (speed >= 2) & ~can).any())

    def total(x):
        return int(x[1:].sum())

    def show(a):
        return float(a[0]) if defined[0] else ""

    stats = dict(
        draws=n,
        valid=total(valid),
        passes=int(ok[0]),
        mine=total(ok),
        rival=total(defined),
        both=total(joint),
        quicker=total(joint & (speed > 1)),
        twice=total(joint & (speed >= 2)),
        ceiling=total(joint & can),
        possible=total(defined & can),
        winner=names[winner[0]] if defined[0] else "none",
        subject_s=float(price[focus]),
        best_s=show(other),
        setup_s=float(setup),
        allowed_s=show(0.5 * other - setup),
    )
    for k, data in (("speed", speed), ("f1", 100 * delta[:, 0]), ("source", 100 * delta[:, 1])):
        stats[k] = show(data)
        for t, x in zip(("lo", "med", "hi"), spread(data[1:][defined[1:]]), strict=True):
            stats[k + "_" + t] = x
    counts = []
    for j in [-1, *range(len(names))]:
        freq = total(winner == j)
        if freq or winner[0] == j:
            counts.append(
                dict(
                    name="none" if j < 0 else names[j],
                    full=int(winner[0] == j),
                    draws=freq,
                    mine=total((winner == j) & ok),
                )
            )
    check(sum(v["draws"] for v in counts) == n and sum(v["mine"] for v in counts) == total(ok))
    return stats, counts


def compare(data, archive):
    check(tuple(data["names"]) == NAMES)
    v = data["cost"]
    check(v.shape == (len(PROGRAMS), 2, len(COSTS)))
    y = samples(data["count"], data["scores"], archive)
    target = np.maximum(y[:, EIGHT, :, :4], archive["reference"][:, None, :])
    summary = []
    shares = []
    for width in (2, 4):
        for eps in TOLERANCE:
            valid, passed = gate(y, target, width, eps)
            if width == 4:
                check(np.array_equal(valid, archive["valid"]))
            else:
                check(valid.all())
            for kind, key in COSTS_BY_SETUP.items():
                price = v[:, :, COSTS.index(kind)].mean(1)
                setup = float(v[FOCUS, :, COSTS.index(key)].mean())
                for name, pool in POOLS.items():
                    winner = choose(price, passed, pool)
                    a, b = analyze(passed, valid, winner, price, setup, y)
                    meta = dict(
                        measures=width,
                        tolerance=eps,
                        clock=kind,
                        pool=name,
                        methods=int(pool.sum()),
                        qualified=int((passed[0] & pool).sum()),
                    )
                    summary.append(dict(**meta, **a))
                    shares.extend(dict(**meta, **row) for row in b)
    return dict(races=summary, winners=shares)
