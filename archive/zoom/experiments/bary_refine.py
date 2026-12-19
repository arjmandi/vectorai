"""How much fitting is possible without changing aggregate mass or messages?"""

import mlx.core as mx
import numpy as np

from src.bary_law import box, norm2, system
from src.bary_refine import anchor, refine

from .bary_check import SIZES, draw, save

METHODS = ("free", "cone", "frozen", "fixed", "moving")
STEPS = (1, 2, 4, 8, 16)


def measurements(problem, v, p, k, rule):
    d = problem.diagonal
    original = anchor(problem)
    conserved = d.T @ original
    added = conserved[0, 0]
    initial = problem.loss(problem.x0 + original)
    if min(initial, added) <= 0:
        raise ArithmeticError("Missing signal")
    c, r = box(v)
    y = p @ v
    before = initial
    excess = 0.0
    for step, z in enumerate(refine(problem, max(STEPS), rule), 1):
        x = z + problem.x0
        objective = problem.loss(x)
        excess = max(excess, (objective - before) / initial)
        before = objective
        if step not in STEPS:
            continue
        totals = d.T @ z
        gap = np.sqrt(norm2(totals - conserved)[0]) / added
        mass = x[:, 0]
        good = mass > 0
        overflow = np.abs(z[:, 1:]) - z[:, :1]
        msg = x[good, 1:] / mass[good, None]
        box_violation = max(0.0, np.max(np.abs(msg)) - 1.0) if good.any() else 0.0
        pred = p[:, k] @ x
        valid = pred[:, 0] > 0
        estimate = c + r * (pred[valid, 1:] / pred[valid, :1])
        error = (estimate - y[valid]) ** 2
        if valid.sum() == 0:
            raise ArithmeticError("All test denominators are nonpositive")
        residual = problem.a @ x - problem.b
        yield dict(
            rule=rule,
            steps=step,
            positions=len(k),
            loss=objective,
            fraction=objective / initial,
            increase=excess,
            conservation=gap,
            mass_error=np.sqrt(np.mean(residual[:, 0] ** 2)),
            content_error=np.sqrt(np.mean(residual[:, 1:] ** 2)),
            cone_violation=max(float(overflow.max()), 0.0),
            box_violation=box_violation,
            invalid_mass=int((~good).sum()),
            nonpositive=int((~valid).sum()),
            queries=len(p),
            valid=int(valid.sum()),
            test_squared=float(error.sum() / v.shape[1]),
            rms=np.sqrt(error.mean()),
        )


def summary(rows):
    for width in (0.5, 2.0, 5.0, 0.0):
        for method in METHODS:
            for n in STEPS:
                sub = [
                    x
                    for x in rows
                    if (not width or x["width"] == width)
                    and x["rule"] == method
                    and x["steps"] == n
                ]
                stats = dict(width=width, rule=method, steps=n, heads=len(sub))
                for k in ("loss", "fraction", "mass_error", "content_error", "rms"):
                    stats[k] = np.mean([x[k] for x in sub])
                for k in ("invalid_mass", "nonpositive", "queries", "valid", "test_squared"):
                    stats[k] = sum(x[k] for x in sub)
                for k in ("increase", "conservation", "cone_violation", "box_violation"):
                    stats[k] = max(x[k] for x in sub)
                stats["pooled_rms"] = np.sqrt(stats["test_squared"] / stats["valid"])
                yield stats


def main():
    mx.set_default_device(mx.cpu)
    rows = []
    for width in (0.5, 2.0, 5.0):
        for seed in range(174301, 174317):
            (p, v, j, _), _ = draw(seed, width)
            rng = np.random.default_rng(seed + 1000000)
            score = rng.normal(size=p.shape) * width
            exp = np.exp(score - score.max(axis=-1, keepdims=True))
            test = exp / exp.sum(axis=-1, keepdims=True)
            for h, size in enumerate(SIZES):
                k = j[h, :size]
                problem = system(p[h], v[h], k)
                for rule in METHODS:
                    for m in measurements(problem, v[h], test[h], k, rule):
                        rows.append(dict(width=width, seed=seed, head=h, **m))
    panel = list(summary(rows))
    if len(rows) != 4800 or len(panel) != 100:
        raise ArithmeticError("Incomplete panel")
    save("refine_cases", rows)
    save("refine", panel)
    for r in panel:
        if not np.isfinite([v for k, v in r.items() if k != "rule"]).all() or r["increase"] > 1e-10:
            raise ArithmeticError("Invalid numbers or rising calibration loss")
        if r["rule"] != "cone" and r["conservation"] > 1e-10:
            raise ArithmeticError("Changed a required total")
        if r["rule"] != "free" and (
            r["box_violation"] > 1e-10 or r["invalid_mass"] or r["nonpositive"]
        ):
            raise ArithmeticError("Constrained method left the box")
        if not r["width"] and r["steps"] == 16:
            print(r["rule"], r["fraction"], r["conservation"], r["pooled_rms"])


if __name__ == "__main__":
    main()
