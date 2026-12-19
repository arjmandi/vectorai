"""Conservation, integration and finite precision checks on random softmax heads."""

import csv
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import numpy as np

from src.bary_fit import Rule, fit
from src.bary_law import box, decode, direct, lift, norm2, system
from src.folio_fit import Rows

ROOT = Path(__file__).resolve().parents[1]
SIZES = (4, 12, 24, 48)
RESOLUTIONS = (1, 2, 4, 8, 16, 32, 64)


def save(name, table):
    with (ROOT / f"results/bary_{name}.csv").open("w") as f:
        out = csv.DictWriter(f, fieldnames=table[0])
        out.writeheader()
        out.writerows(table)


def single(x):
    return mx.array(x.astype("f"))


def draw(seed, width):
    rng = np.random.default_rng(seed)
    scores = rng.normal(size=(4, 128, 64)) * width
    exp = np.exp(scores - scores.max(-1, keepdims=True))
    p = exp / exp.sum(-1, keepdims=True)
    v = rng.normal(size=(4, 64, 16))
    v[:, :, 0] = 2.25
    g = rng.normal(size=p.shape)
    dp = p * (g - (g * p).sum(-1, keepdims=True))
    j = np.stack([rng.permutation(64)[: max(SIZES)] for _ in SIZES])
    original = np.take_along_axis(v, j[:, :, None], axis=1)
    cols = np.take_along_axis(p, j[:, None, :], axis=2)
    dcols = np.take_along_axis(dp, j[:, None, :], axis=2)
    tensors = (
        Rows(single(cols), single(p @ v), single(dcols), single(dp @ v)),
        single(original),
        single(v),
        SIZES,
    )
    return (p, v, j, dp), tensors


def study(problem, p, v, j):
    c, r = box(v)
    baseline = problem.x0
    exact = problem.exact(1)
    d = problem.diagonal[:, 0]
    gamma = problem.w[:, 0] * problem.a.sum(1)

    def total(x):
        return gamma @ (problem.a @ x - problem.b)

    def size(x):
        return np.sqrt(d @ norm2(x - exact))

    table, _ = direct(p, lift((v - c) / r), j, problem.w)
    delta = abs(table - problem.euler(constrain=False)) / (1 + np.abs(table))
    initial = total(baseline)
    scale = np.sqrt(norm2(initial))
    if min(size(baseline), scale) <= 0:
        raise ArithmeticError("Zero signal")
    for n in (*RESOLUTIONS, 0):
        factor = (1 - 1 / n) ** n if n else np.exp(-1.0)
        x = problem.euler(n, 1 / n, False) if n else exact
        err = total(x)
        yield (
            n,
            dict(
                coefficient=size(x) / size(baseline),
                conservation=np.sqrt(norm2(err)) / scale,
                predicted=factor,
                identity=np.sqrt(norm2(err - factor * initial)) / scale,
                direct=float(delta.max()),
            ),
        )


def reduce(table, keys):
    rows = []
    for group, values in sorted(table.items()):
        stats = dict(zip(keys, group, strict=True), heads=len(values))
        for key in values[0]:
            data = [u[key] for u in values]
            if not np.isfinite(data).all():
                raise ArithmeticError("Nonfinite numerical comparison")
            stats[key] = float(np.mean(data))
            stats["max_" + key] = float(np.max(data))
        rows.append(stats)
    return rows


def compare(parameters, tensors, width, power, derivative, precision, ode):
    p, v, j, dp = parameters
    problems = []
    for h, size in enumerate(SIZES):
        k = j[h, :size]
        z = system(p[h], v[h], k, power, dp[h] if derivative else None)
        problems.append(z)
        if not derivative:
            for n, row in study(z, p[h], v[h], k):
                ode[width, power, n].append(row)
    for count in (1, 4, 16):
        w, y = (np.asarray(z) for z in fit(*tensors, Rule(power, count, derivative)))
        for h, size in enumerate(SIZES):
            target = problems[h]
            coefficients = target.euler(count)
            log, msg = decode(coefficients, v[h])
            stored = y[h, :size]
            full = v[h].astype("f")
            delta = abs(stored - msg)
            err = abs(np.log(w[h, :size, 0]) - log)
            overflow = (stored > full.max(0)) | (stored < full.min(0))
            excess = target.loss(coefficients) - target.loss(target.x0)
            precision[width, power, int(derivative), count].append(
                dict(
                    log_mass=err.max(),
                    value=delta.max(),
                    rms=np.sqrt((delta**2).mean()),
                    escaped=overflow.sum(),
                    bad_mass=(w[h, :size] < 1.0).sum(),
                    nonfinite=(~np.isfinite(w[h, :size])).sum() + (~np.isfinite(stored)).sum(),
                    increase=max(0.0, excess) / (1.0 + target.loss(target.x0)),
                )
            )


def main():
    mx.set_default_device(mx.cpu)
    ode, precision = defaultdict(list), defaultdict(list)
    for width in (0.5, 2.0, 5.0):
        for seed in range(16):
            params, tensors = draw(173301 + seed, width)
            for power in (0, 1, 2):
                for derivative in (False, True):
                    compare(params, tensors, width, power, derivative, precision, ode)
    output = reduce(ode, ("width", "power", "steps"))
    checks = reduce(precision, ("width", "power", "derivative", "steps"))
    if len(output) != 72 or len(checks) != 54 or any(r["heads"] != 64 for r in output + checks):
        raise ArithmeticError("Incomplete panel")
    save("integration", output)
    save("precision", checks)
    print(
        "integration",
        len(output),
        "precision",
        len(checks),
        "max identity error",
        max(r["max_identity"] for r in output),
    )
    if max(r["max_identity"] for r in output) > 1e-8 or any(
        r["max_escaped"] + r["max_bad_mass"] + r["max_nonfinite"] + r["max_increase"] > 1e-10
        for r in checks
    ):
        raise ArithmeticError("Conservation, range or descent failed")


if __name__ == "__main__":
    main()
