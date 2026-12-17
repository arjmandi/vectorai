"""Independent check of centered edge velocities and of complete accepted designs."""

import numpy as np

from src.hickory import Design
from src.juniper import demand
from src.redwood import centered, consistent, stable
from src.velocity_store import check_seals

from .common import write
from .hickory_check import Enumeration, discrepancy, graph


def finite(seed):
    obj = Enumeration(graph(seed))
    rng = np.random.default_rng(5500 + seed)
    x = rng.uniform(0.1, 1.0, size=len(obj.paths))
    law = obj.project(x / x.sum())
    p = obj.probability(law)
    design = Design.on(law)
    old = design.measure(law)
    ell, ld = obj.full(p)
    field = centered(law, old)
    v = p @ (ell - old.rank) ** 2
    exact = p * (ell - old.rank)
    direction = 0.0
    for i, (g, a) in enumerate(zip(law.pair, field.scores, strict=True)):
        fg = np.zeros_like(g)
        np.add.at(fg, tuple(obj.paths[:, i : i + 2].T), exact)
        direction = max(direction, discrepancy(g * a, fg))
    size = len(law.marginal) / sum(np.count_nonzero(m) for m in law.marginal)
    h = field.clip(size)
    # This represents *pair sums* of signed path weights, not a path law in general.
    reference = obj.project(p * (1 + h * (ell - old.rank)))
    trial, adjustment = consistent(field.pairs(law, h), law)
    a = max(discrepancy(m, t) for m, t in zip(trial.pair, reference.pair, strict=True))
    rejected = 0
    for _ in range(32):
        obj_step = stable(design, law, old, size)
        move = obj_step.move
        demand(not move.invalid and move.h == field.clip(size))
        ref = obj.project(p * (1 + move.h * (ell - old.rank)))
        prob = obj.probability(ref)
        exact_ell, vol = obj.full(prob)
        demand(abs(vol - ld - move.gain) < 1e-8)
        if move.accepted:
            demand(vol - ld >= move.h * v / 4 - 1e-8)
            break
        demand(move.state is law and move.info is old)
        rejected += 1
        size = move.h / 2
    else:
        raise ArithmeticError("No acceptable centered step")
    error = dict(
        drift=field.drift,
        direction=direction,
        variance=discrepancy(field.variance, v),
        joint=a,
        correction=adjustment,
        probability=discrepancy(obj.probability(move.state), prob),
        volume=abs(move.gain - (vol - ld)),
        peak=discrepancy(move.info.peak, exact_ell.max()),
    )
    demand(max(error.values()) < 1e-7 and np.isfinite(list(error.values())).all())
    return dict(seed=seed, paths=len(p), d=old.rank, step=move.h, backtracks=rejected, **error)


def run():
    check_seals(
        "REDWOOD-PLAN",
        "REDWOOD-CORE",
        "REDWOOD-CHECK-CODE",
        "JUNIPER-CORE",
        "HICKORY-CORE",
        "HICKORY-CHECK-CODE",
    )
    rows = [finite(k) for k in range(512)]
    write("redwood_check", rows)
    print(
        "trials",
        len(rows),
        "paths",
        sum(r["paths"] for r in rows),
        "worst",
        max(max(list(r.values())[5:]) for r in rows),
    )


if __name__ == "__main__":
    run()
