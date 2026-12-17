"""Independent finite-distribution comparisons for the entropy step."""

import sys

import numpy as np
from scipy.special import softmax

from src.hickory import Design, Law
from src.juniper import demand, divergence, extrapolate, step, tilt
from src.velocity_store import check_seals

from .common import write
from .hickory_check import Enumeration, discrepancy, graph


def finite(seed):
    links = graph(seed)
    obj = Enumeration(links)
    rng = np.random.default_rng(5500 + seed)
    x = rng.uniform(0.1, 1.0, size=len(obj.paths))
    law = obj.project(x / x.sum())
    p = obj.probability(law)
    design = Design.on(law)
    info = design.measure(law)
    ell, ld = obj.full(p)
    h = 0.5 / ell.max()
    ref = softmax(np.log(p) + h * ell)
    next_step = step(design, law, info, "exp", h)
    demand(next_step.accepted and not next_step.invalid)
    q = obj.probability(next_step.state)
    _, new_vol = obj.full(ref)
    kl = p @ (np.log(p) - np.log(ref))
    dkl = divergence(law, next_step.state)
    demand(kl <= h * (new_vol - ld) + 1e-8)
    # Check the slope also in a signed perturbation via the opposite potential.
    eps = 1.0e-5 / max(1.0, info.peak / info.rank)
    plus = tilt(law, info.steps, eps / info.rank)
    minus = tilt(law, [-z for z in info.steps], eps / info.rank)
    actual = (obj.probability(plus) - obj.probability(minus)) / (2 * eps)
    add, size, var = extrapolate(law, info, 1 / info.rank)
    v = p @ (ell - info.rank) ** 2
    ij = obj.project(p * (1 + size * (ell - info.rank)))
    error = dict(
        probability=discrepancy(q, ref),
        kl=abs(dkl - kl),
        determinant=abs(next_step.gain - (new_vol - ld)),
        accept_error=max(0.0, kl - h * (new_vol - ld)),
        derivative=discrepancy(actual, p * (ell / info.rank - 1)),
        extrapolation=max(discrepancy(a, b) for a, b in zip(ij.pair, add.pair, strict=True)),
        variance=discrepancy(var, v),
        marginal=max(
            discrepancy(a, b)
            for a, b in zip(obj.project(q).pair, next_step.state.pair, strict=True)
        ),
    )
    demand(max(error.values()) < 1.0e-7 and np.all(np.isfinite(list(error.values()))))
    return dict(seed=seed, paths=len(p), d=info.rank, step=h, **error)


def binary(n):
    p = np.array([0.75, 0.25])
    law = Law([np.outer(p, p)] * (n - 1))
    design = Design.on(law)
    start = design.measure(law)
    h = 3 * np.log(3) / 8
    best = step(design, law, start, "exp", h)
    demand(best.accepted and start.rank == n + 1)
    additive = start.update(law)
    gain = best.info.logdet - start.logdet
    old = max(abs(t[0] - 0.5) for t in additive.marginal)
    new = max(abs(t[0] - 0.5) for t in best.state.marginal)
    leverage = design.measure(additive).relative
    demand(
        max(
            abs(old - 0.25 * (n - 1) / (n + 1)),
            new,
            abs(start.peak - (3 * n + 1)),
            abs(gain - n * np.log(4 / 3)),
            abs(best.info.relative - 1.0),
        )
        < 1e-7
    )
    return dict(
        levels=n,
        rank=n + 1,
        unit_bias=old,
        exp_bias=new,
        initial=start.relative,
        multiplicative=leverage,
        step=h,
        tilted=best.info.relative,
        gain=gain,
        reverse=divergence(law, best.state),
    )


def run():
    check_seals(
        "JUNIPER-PLAN", "JUNIPER-CORE", "JUNIPER-CHECK-CODE", "HICKORY-CORE", "HICKORY-CHECK-CODE"
    )
    rows = [finite(seed) for seed in range(512)]
    cases = [binary(n) for n in (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)]
    write("juniper_check", rows)
    write("juniper_binary", cases)
    print("worst", max(max(list(r.values())[4:]) for r in rows))
    print(cases[-1])


if __name__ == "__main__":
    demand(len(sys.argv) == 1)
    run()
