"""Verify the writer independently using double precision and direct evaluation."""

import argparse
import csv
from pathlib import Path

import mlx.core as mx
import numpy as np

from src.folio_data import ROOT
from src.folio_fit import Fit, addresses, mass, rankings, samples, solve
from src.folio_law import field, fit_mass, fit_values

RULES = ("response", "slope", "pair", "mass", "value")


def instance(seed):
    rng = np.random.default_rng(358100 + seed)
    h, r, n, m, d = 3, 47 + 4 * seed, 37 + 3 * seed, 9 + seed, 16
    q, k, v = [rng.standard_normal((h, size, d)).astype("f") for size in (r, n, n)]
    q *= 0.75 + 0.2 * seed
    return q, k, v, m


def maxdiff(a, b):
    return float(np.max(np.abs(a - b)))


def check(seed, method):
    q, k, v, m = instance(seed)
    x, y, z = map(mx.array, (q, k, v))
    cfg = Fit(method)
    peak = rankings("peak", y, x, 19)
    j = addresses("peak", y, m, peak)
    rows = samples(x, y, z, j, cfg, limit=19)
    weight = mass(rows, cfg)
    v0 = mx.take_along_axis(z, j[:, :, None], axis=1)
    result, reg = solve(rows, weight, v0, cfg)
    mx.eval(j, weight, result, reg, *rows.arrays())
    report = []
    for i, cols in enumerate(np.array(j)):
        logits = q[i].astype(float) @ k[i].astype(float).T / np.sqrt(k.shape[2])
        ref = field(logits)
        sel = np.sort(np.argsort(-ref.prob.max(0))[:m])
        np.testing.assert_array_equal(sel, cols)
        val = v[i].astype(float)
        step = cfg.step
        if method == "pair":
            scores = np.vstack(
                [
                    t * logits[start : start + 19]
                    for start in range(0, len(logits), 19)
                    for t in (1 - step, 1 + step)
                ]
            )
            ref = field(scores)
        p = ref.prob[:, cols]
        d = ref.rate[:, cols]
        drift = max(maxdiff(p, np.array(rows.p[i])), maxdiff(ref.prob @ val, np.array(rows.y[i])))
        if cfg.derivative:
            drift = max(
                drift,
                maxdiff(d, np.array(rows.dp[i])),
                maxdiff(ref.rate @ val, np.array(rows.dy[i])),
            )
        slope = cfg.step if method in ("mass", "slope") else 0
        w = fit_mass(p, d, slope, cfg.low, cfg.high)
        actual = np.array(weight[i, :, 0]).astype(float)
        if np.any(actual <= 0) or not np.isfinite(actual).all():
            raise ArithmeticError("Invalid weight")

        def obj(u, p=p, d=d, slope=slope):
            return float(np.mean((p @ u - 1) ** 2 + (slope * (d @ u)) ** 2))

        value_step = step if method in ("value", "slope") else 0.0
        _, _, h, g = ref.restrict(cols, actual)
        gram = h.T @ h + value_step**2 * (g.T @ g)
        penalty = cfg.ridge * max(np.mean(np.diag(gram)), 1.0e-6)
        reference = fit_values(h, g, ref.prob @ val, ref.rate @ val, val[cols], value_step, penalty)
        got = np.array(result[i])
        report.append(
            dict(
                seed=seed,
                method=method,
                head=i,
                probes=len(q[i]),
                keys=len(k[i]),
                kept=m,
                reduction=drift,
                raw=obj(np.ones(m)),
                optimal=obj(w),
                fitted=obj(actual),
                extra=obj(actual) - obj(w),
                ridge=abs(float(reg[i].item()) - penalty),
                value=maxdiff(reference, got),
                size=np.max(np.abs(got)),
            )
        )
    return report


def certify(report):
    for row in report:
        if not np.all(np.isfinite([v for k, v in row.items() if k not in ("method", "device")])):
            raise ArithmeticError("Invalid calculation")
        if (
            row["reduction"] > 2.0e-5
            or row["ridge"] > 1.0e-5
            or row["value"] > 2.0e-3
            or row["extra"] < -1.0e-7
            or row["extra"] > 2.0e-3
            or row["fitted"] > row["raw"] + 1.0e-6
        ):
            raise ArithmeticError(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("device", choices=("cpu", "gpu"))
    args = parser.parse_args()
    mx.set_default_device(getattr(mx, args.device))
    rows = [
        dict(device=args.device, **v)
        for seed in range(8)
        for method in RULES
        for v in check(seed, method)
    ]
    certify(rows)
    with Path(ROOT / f"results/folio_audit_{args.device}.csv").open("w") as out:
        w = csv.DictWriter(out, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(
        args.device,
        len(rows),
        {k: max(r[k] for r in rows) for k in ("reduction", "extra", "ridge", "value", "size")},
        flush=True,
    )


if __name__ == "__main__":
    main()
