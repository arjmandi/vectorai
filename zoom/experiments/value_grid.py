"""Numerical resolution audit. Replay every rule on a common saved (in-memory) mesh."""

import json
from time import perf_counter as clock

import numpy as np
import pandas as pd

from src.allowance import SCALE, choose
from src.offer_accuracy import LEVELS, UNITS, candidate, intersect, refine, study, upper
from src.opportunity_net import distribution

from .common import write
from .hard_batch import groups
from .value_data import ROOT
from .value_read import PICK, Calls, menu, models
from .value_select import DECISION, aggregate

TOLERANCES = (1.0e-3, 1.0e-5, 1.0e-6)


def grid_stats(points, grid):
    truth, extent, mass, count, cells = points.transpose(2, 0, 1)
    out = []
    for i, steps in enumerate(LEVELS):
        for kind, label in enumerate(("score", "excess")):
            z = grid[:, :, i, kind, :]
            lo, hi = z[..., 0], z[..., 1]
            miss = max((lo - truth).max(), (truth - hi).max(), 0.0)
            bound = (mass * (1.0 - 1.0 / np.maximum(count, 1)) if kind else extent) / steps
            e = abs((lo + hi) * 0.5 - truth)
            delta = hi - lo
            assert miss < 1.0e-11 and (delta - bound).max() < 1.0e-11
            assert np.all(delta >= -1.0e-13)
            out.append(
                dict(
                    kind=label,
                    steps=steps,
                    pairs=truth.size,
                    active=(cells > 0).sum(),
                    largest_range=extent.max(),
                    largest_mass=mass.max(),
                    most_cells=cells.max(),
                    cells=cells.sum(),
                    miss=miss,
                    mean_error=e.mean(),
                    p99_error=np.quantile(e, 0.99),
                    max_error=e.max(),
                    certified_width=delta.max(),
                    mean_width=delta.mean(),
                    max_violation=max((delta - bound).max(), 0.0),
                )
            )
    return out


def checks(cost, quota, truth, g, original):
    n, m = cost.shape
    levels = {}
    i = np.arange(n)
    out, plans = [], {}
    extra = np.broadcast_to(truth[..., None, None], (n, m, 1, 2))
    t = clock()
    ref = choose(np.rint(truth * UNITS).astype(int), cost, quota).actions
    direct = clock() - t
    best = truth[i, ref].sum()

    def record(label, plan, bound, loose, time, rounds, depths, expected=None):
        err = (best - truth[i, plan].sum()) / n
        assert err <= bound / n + 1.0e-12 and bound <= loose + 1.0e-12
        if expected is not None:
            assert bound <= expected * n
        dd = np.bincount(depths.ravel(), minlength=len(LEVELS) + 1)
        use = np.cumsum(dd[::-1])[::-1]
        # Nominal panels visited, with and without reusing nested grid knots.
        marks = np.array([*LEVELS, LEVELS[-1]])
        trace = np.r_[np.cumsum(LEVELS), sum(LEVELS)]
        out.append(
            dict(
                method=label,
                n=n,
                pairs=n * m,
                tokens=cost[i, plan].sum(),
                rounds=rounds,
                seconds=time,
                gap=bound / n,
                no_cancel=loose / n,
                observed=err,
                observed_upper=err + 1 / UNITS,
                changed=(ref != plan).sum(),
                old_changed=(original != plan).sum(),
                exact=use[-1],
                updates=depths.sum(),
                grid=int(dd @ marks),
                all_grid=int(dd @ trace),
                **{f"at_{depth}": u for depth, u in zip(LEVELS, use[:-1], strict=True)},
            )
        )
        plans[label] = plan

    full = np.zeros_like(cost)
    # This control requires no mesh. Accounting columns are adjusted below.
    record("direct", ref, n / UNITS, n / UNITS, direct, 1, full)
    out[-1].update(grid=0, all_grid=0, at_1=0, exact=n * m)
    for k, kind in enumerate(("score", "excess")):
        levels[k] = intersect(np.concatenate((g[:, :, :, k, :], extra), axis=2), 1.5)
        for j, r in enumerate(LEVELS):
            lo = levels[k][:, :, j, 0]
            hi = levels[k][:, :, j, 1]
            t = clock()
            plan = candidate(cost, quota, lo, hi)
            bound, _ = upper(cost, quota, lo, hi, plan)
            dt = clock() - t
            loose, _ = upper(cost, quota, lo, hi, plan, False)
            record(f"{kind}_{r}", plan, bound, loose, dt, 1, np.full_like(cost, j))
    for tol in TOLERANCES:
        t = clock()
        result = refine(cost, quota, levels[1], tol)
        dt = clock() - t
        box = np.take_along_axis(levels[1], result.indices[:, :, None, None], axis=2).squeeze(2)
        loose, _ = upper(cost, quota, box[:, :, 0], box[:, :, 1], result.plan, False)
        record(
            f"adaptive_{tol:g}",
            result.plan,
            result.upper,
            loose,
            dt,
            result.rounds,
            result.indices,
            tol,
        )
    return out, plans


def run():
    config = json.loads(DECISION.read_bytes())["model"]
    assert config["weight"] == 0.5 and config["cap"] == 96 and config["k"] == 8
    c = Calls("test")
    m = menu(c.a)
    law = distribution(models(json.loads(PICK.read_bytes())["chosen"]), c.a, 8).verify()
    w = config["weight"]
    with np.load(ROOT / "value_test.npz") as f:
        original = f["choice"][f["keys"].tolist().index("8_law|96")]
    blocks = groups(c.a, c.split)
    t = clock()
    base = m.estimate(law, w)
    dt = clock() - t
    t = clock()
    points, grid = study(law, m, w)
    study_time = clock() - t
    truth = points[:, :, 0]
    maxdiff = abs(truth - base).max()
    assert maxdiff < 1.0e-11
    write("value_grid_mesh", grid_stats(points, grid))
    print("ready", len(blocks), dt, study_time, maxdiff, flush=True)
    records, chosen = [], {}
    old = np.rint(SCALE * (base - base[:, :1])).astype(int)
    for ix, b in enumerate(blocks):
        quota = len(b) * config["cap"]
        cost = m.cost[b]
        raw = choose(old[b], cost, quota)
        np.testing.assert_array_equal(raw.actions, original[b, 0])
        rows, plans = checks(cost, quota, truth[b], grid[b], original[b, 0])
        for r in rows:
            records.append(dict(block=ix, **r))
        for name, plan in plans.items():
            chosen.setdefault(name, np.full(c.n, -1))[b] = plan
        if ix % 10 == 0:
            print(ix, rows[-1]["rounds"], round(rows[-1]["seconds"], 3), flush=True)
    write("value_grid_blocks", records)
    df = pd.DataFrame(records)
    out = []
    for name, p in chosen.items():
        assert p.min() >= 0
        y, j, width = c.trial(m, law, p, w)
        row = df[df.method == name]
        stats = aggregate(c, y)
        out.append(
            dict(
                method=name,
                **stats,
                cost=row.tokens.sum() / c.n,
                paid=(width > 0).sum(),
                changed=row.changed.sum(),
                old_changed=row.old_changed.sum(),
                answers_changed=((j != original[:, 1]) | (width != original[:, 2])).sum(),
                time=row.seconds.sum(),
                rounds=row["rounds"].mean(),
                max_rounds=row["rounds"].max(),
                gap=row.gap.max(),
                no_cancel=row.no_cancel.max(),
                mean_gap=np.average(row.gap, weights=row.n),
                loss=np.average(row.observed, weights=row.n),
                loss_upper=np.average(row.observed_upper, weights=row.n),
                reached=row.at_1024.sum(),
                updated=row.at_4.sum(),
                exact=row.exact.sum(),
                mesh=row.grid.sum(),
                cumulative=row.all_grid.sum(),
                ratio=row.grid.sum() / (truth.size * 1024),
                **{f"pass_{t:g}": (row.gap <= t).sum() for t in TOLERANCES},
            )
        )
    write(
        "value_grid_times",
        [
            dict(
                direct=dt,
                mesh=study_time,
                disagreement=maxdiff,
                blocks=len(blocks),
                actions=truth.size,
            )
        ],
    )
    write("value_grid_summary", out)
    print(
        pd.DataFrame(out)[["method", "time", "gap", "loss", "changed", "f1", "ratio"]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    run()
