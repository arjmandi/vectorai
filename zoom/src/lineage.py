"""Reprice previously delivered decisions. No encoders, labels or model fitting."""

from itertools import pairwise

import numpy as np

from .azalea_compare import compare, weights
from .guten import WIDTHS, check


def nested_panel(x):
    """Distinguish a joint rule from independent winners at each word allowance."""
    names = x["methods"].tolist()
    main = "certified_1024__coupled"
    ref = "fitted_mean__coupled"
    j = names.index(main)
    check(x["hit"].shape == (60, 30, 93, 3) and len(set(names)) == len(names) == 93)
    nested = np.array([not k.endswith("__independent") for k in names])
    check(not x["lost"][:, :, nested].any() and not x["audit"][:, :, nested, :, 4].any())
    check(not (x["hit"][:, :, nested, :-1] & ~x["hit"][:, :, nested, 1:]).any())
    direct = list(range(42))
    check(not any(names[k].startswith(("certified_", "repair_")) for k in direct))
    families = dict(
        own_start=[names.index(ref)],
        joint_only=[k for k in direct if names[k].endswith("__coupled")],
        nested_only=[k for k in direct if nested[k]],
        registered_local=direct + [names.index("certified_1024__independent")],
    )
    check([len(v) for v in families.values()] == [1, 14, 28, 43])
    totals = x["hit"].sum(1)
    w = weights(60)
    pairs = []
    for group, ids in families.items():
        check(j not in ids)
        pairs.extend(compare(w, group, main, totals[:, j], [names[k] for k in ids], totals[:, ids]))
    return pairs


def opportunities(hit, menu, guarded, free, present):
    """Count first cause of failure under a sequence of relaxed restrictions."""
    check(hit.ndim == 3 and hit.shape[-1] == len(WIDTHS))
    z = [np.zeros_like(hit), hit, menu, guarded, free, present, np.ones_like(hit)]
    check(all(a.shape == hit.shape and a.dtype == np.dtype(bool) for a in z))
    check(all((a <= b).all() for a, b in pairwise(z)), "Non-nested ceilings")
    keys = ("delivered", "skipped", "outside_menu", "cue_cost", "too_long", "absent")
    parts = np.array([(b & ~a).sum((0, 1)) for a, b in pairwise(z)])
    n = int(np.prod(hit.shape[:2]))
    check((parts.sum(0) == n).all())
    return [
        dict(width=w, n=n, **dict(zip(keys, row, strict=True)))
        for w, row in zip(WIDTHS, parts.T, strict=True)
    ]


def crossover(ordinary, strong):
    """Break-even fraction, given sums of squared errors A minus B at two strengths.

    Exclude ties at both endpoints (no unique threshold) and no crossing.
    """
    a, b = np.broadcast_arrays(np.asarray(ordinary, float), np.asarray(strong, float))
    check(np.isfinite(a).all() and np.isfinite(b).all())
    x = np.full(a.shape, np.nan)
    np.divide(-a, b - a, out=x, where=a != b)
    return np.where((0 <= x) & (x <= 1), x, np.nan)


def percentiles(x):
    check(len(x) > 2000 and np.all(np.isfinite(x)))
    return np.quantile(x[1:], [0.025, 0.975])


def direction_panel(data):
    """Condition on titles. A stronger copy of a question has its original weight."""
    names = data["methods"].tolist()
    owner = data["owner"]
    check(len(owner) == 406 and len(names) == 41 and data["mass"].shape == (7, 42, 406, 4))
    a, b = [data["strength"].tolist().index(t) for t in (1.0, 2.0)]
    work = data["totals"][[a, b]]
    origin = data["mass"][[a, b]].argmax(-1)
    check(work.shape == (2, 41, 406, 6))
    # Reproduce the RAYS draw order in small batches to bound working memory.
    rng = np.random.default_rng(7841)
    w = np.zeros((20001, len(owner)), np.int16)
    w[0] = 1
    for k in np.unique(owner):
        ids = np.flatnonzero(owner == k)
        n = len(ids)
        for start in range(1, len(w), 500):
            sample = rng.integers(n, size=(500, n)) + n * np.arange(500)[:, None]
            w[start : start + 500, ids] = np.bincount(sample.ravel(), minlength=n * 500).reshape(
                500, n
            )
    check(np.all(w.sum(1) == 406))
    methods = [
        ("selected", "field256", "direct"),
        ("matched_rows", "field256", "direct256"),
        ("same_directions", "fixed_slope256", "fixed_center256"),
    ]
    rows = []
    for label, m, alt in methods:
        j, k = names.index(m), names.index(alt)
        check(np.array_equal(work[:, j, :, ::2][..., :2], work[:, k, :, ::2][..., :2]))
        for metric, col in [("response", 0), ("contrast", 2)]:
            # One column per strength. The common true energy is mixed in the same proportions.
            power, left, right = [
                w @ work[:, method, :, c].T for method, c in ((j, col), (j, col + 1), (k, col + 1))
            ]
            check((power > 0).all() and (left >= 0).all() and (right >= 0).all())
            mask = np.isfinite(th := crossover(*(left - right).T))
            valid = int(mask[1:].sum())
            ci = np.quantile(th[1:][mask[1:]], [0.025, 0.975]) if valid else ("", "")
            for fraction in (0, 0.1, 0.25, 0.5, 0.75, 0.9, 1):
                mix = np.array([1 - fraction, fraction])
                u, v = [100 * np.sqrt((s @ mix) / (power @ mix)) for s in (left, right)]
                lo, hi = percentiles(u - v)
                rows.append(
                    dict(
                        family=label,
                        metric=metric,
                        mine=m,
                        rival=alt,
                        doubled=fraction,
                        n=len(owner),
                        mine_error=u[0],
                        rival_error=v[0],
                        difference=u[0] - v[0],
                        lo=lo,
                        hi=hi,
                        crossover=th[0] if mask[0] else "",
                        crossing_draws=valid,
                        cross_lo=ci[0],
                        cross_hi=ci[1],
                        mine_title_hits=int((origin[0, j] == owner).sum()),
                        mine_title_strong=int((origin[1, j] == owner).sum()),
                        changed_title=int((origin[:, j] != origin[:, k]).sum()),
                        changed_from_full=int((origin[:, j] != origin[:, -1]).sum()),
                        title_comparisons=2 * len(owner),
                        seed=7841,
                        draws=len(w) - 1,
                    )
                )
    return rows


# Keep all seven alternatives, including those sharing a locator with the queue.
# The two alternative schedulers of the same policy are not competitors.
POLICIES = ("queue", "independent", "vote", "selective", "one", "mixture", "earlier", "eight")
PANELS = ("part1", "part2", "part3")
SERVICE_SEED = 413877
METRICS = ("f1", "source", "late", "hard")


def by_article(rows, panel, names=POLICIES):
    """Align the service receipts by article before averaging repeated delivery."""
    arr = []
    order = set()
    for name in names:
        chosen = [r for r in rows if r["panel"] == panel and r["method"] == name]
        groups = {}
        for r in chosen:
            key = int(r["rep"]), int(r["article"])
            check(key not in groups, "Repeated receipt")
            groups[key] = [float(r[c]) for c in ("n", "n", "n_late", "n_hard", *METRICS)]
        reps = sorted({a for a, _ in groups})
        ids = sorted({b for _, b in groups})
        check(ids and len(groups) == len(reps) * len(ids), "Unpaired deliveries")
        order.add(tuple(ids))
        raw = np.array([[groups[a, b] for b in ids] for a in reps])
        check((raw == raw[0]).all(), "Repeated delivery changed quality")
        arr.append(raw.mean(0))
    check(len(order) == 1, "Unpaired articles")
    a = np.stack(arr, axis=1)
    check((a[:, :, :4] == a[:, :1, :4]).all() and (a[:, :, :4] >= a[:, :, 4:] - 1e-8).all())
    return a


def best(timers, quality, tol):
    """Score the trial and reselect the rival on exactly the same observations.

    Rows are a point estimate followed by bootstrap draws. The last policy
    is the reference, so a valid selection always exists on a defined draw.
    """
    t = np.asarray(timers, dtype=float)
    check(t.ndim == 1 and (t > 0).all() and len(t) == quality.shape[1] >= 2)
    check(np.isfinite(quality).all() and tol >= 0)
    ok = np.all(quality + tol + 1e-12 >= quality[:, -1:, :], axis=2)
    valid = ok[:, 0].copy()
    ok[:, 0] = False
    choice = np.argmin(np.where(ok, t, np.inf), axis=1)
    check(np.all(choice > 0))
    return valid, choice, t[choice] / t[0]


def timing(rows, indices):
    """One setup per collection and method, mean elapsed over actual deliveries."""
    setup = {r["category"]: float(r["setup"]) for r in indices}
    check(len(setup) == len(indices) == 3)
    check(
        all(abs(float(r["build"]) + float(r["reopen"]) - float(r["setup"])) < 1e-8 for r in indices)
    )
    times = []
    for method in POLICIES:
        trials = [r for r in rows if r["method"] == method]
        check(trials and all(int(r["n"]) == 10000 for r in trials))
        kind = {"earlier": "single", "eight": "direct"}.get(method, "field")
        times.append(setup[kind] + np.mean([float(r["elapsed"]) for r in trials]))
    return np.array(times)


def service_panel(rows, timing_by_panel, published, draws=10000):
    """Keep observed seconds fixed, vary only the delivered quality sample."""
    rng = np.random.default_rng(SERVICE_SEED)
    parts = {}
    out = []
    for p in PANELS:
        a = by_article(rows, p)
        check(a[:, 0, 0].sum() == 10000)
        n = len(a)
        w = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), draws)])
        parts[p] = (w @ a.reshape(n, -1)).reshape(draws + 1, len(POLICIES), 8)
    for name in (*PANELS, "pooled"):
        take = PANELS if name == "pooled" else [name]
        t = sum(timing_by_panel[p] for p in take)
        sums = sum(parts[p] for p in take)
        pos = sums[:, :, :4] > 0
        scores = sums[:, :, 4:] / np.where(pos, sums[:, :, :4], 1)
        for j, k in enumerate(POLICIES):
            r = published[name, k]
            check(abs(t[j] - float(r["total"])) < 1e-7)
            check(np.allclose(scores[0, j], [float(r[c]) for c in METRICS], atol=1e-9, rtol=0))
        for dims in (2, 4):
            keep = pos[:, :, :dims].all((1, 2))
            check(keep[0] and keep.sum() >= 2001)
            y = scores[keep, :, :dims]
            for tol in (0.0, 0.01):
                good, winner, ratio = best(t, y, tol)
                sel = winner[0]
                out.append(
                    dict(
                        panel=name,
                        measures=dims,
                        tolerance=tol,
                        n=int(sums[0, 0, 0]),
                        f1_delta=100 * (y[0, 0, 0] - y[0, -1, 0]),
                        source_delta=100 * (y[0, 0, 1] - y[0, -1, 1]),
                        trial_qualifies=int(good[0]),
                        seconds=t[0],
                        alternative=POLICIES[sel],
                        other_seconds=t[sel],
                        target=t[sel] / 2,
                        speed_if_qualified=ratio[0] if good[0] else "",
                        joint_observed=int(good[0] and ratio[0] >= 2),
                        draws=draws,
                        defined=len(good) - 1,
                        quality=int(good[1:].sum()),
                        selected_same=int((winner[1:] == sel).sum()),
                        joint=int((good[1:] & (ratio[1:] >= 2)).sum()),
                        seed=SERVICE_SEED,
                    )
                )
    return out


def mixture_curve(table, costs):
    """Recompute the equal-price envelope by pairs of fixed depths."""
    check(
        table.shape[0] == len(costs) and (costs >= 0).all() and (costs <= table.shape[1] - 1).all()
    )
    x = np.full(len(table), -np.inf)
    cap = np.full_like(x, -np.inf)
    for left, v in enumerate(table.T):
        cap = np.maximum(cap, np.where(left <= costs, v, -np.inf))
        x = np.maximum(x, np.where(left == costs, v, -np.inf))
        for right in range(left + 1, table.shape[1]):
            price = (costs - left) / (right - left)
            active = (price >= 0) & (price <= 1)
            line = v + price * (table[:, right] - v)
            x = np.maximum(x, np.where(active, line, -np.inf))
    check(np.all(np.isfinite(x)))
    return x, np.maximum(cap, x)


def adaptive_panel(data, recorded):
    tag = "1535_0"
    counts = data["count"]
    calls = data["bill_" + tag]
    prices = data["price"]
    check(counts[0, 0] == 2048 and calls[0] == 1535 and len(calls) == 10001)
    valid = data["valid"].astype(bool)
    check(valid[0] and np.array_equal(valid, (counts > 0).all(1)))
    depth = calls / counts[:, 0]
    delivered = data["metrics_" + tag][:, :4] / np.where(counts > 0, counts, 1)
    quality = np.max(data["reference"] - delivered, axis=1)
    equal, best_under = mixture_curve(data["envelope"], depth)
    gain = 100 * (delivered[:, 0] - equal)
    strict_gain = delivered[:, 0] > best_under + 1e-12
    lo, hi = percentiles(gain[valid])
    out = []
    for i, tol in enumerate((0.0, 0.01)):
        qualified = quality <= tol + 1e-12
        ratio = prices[:, i] / depth
        cheap = ratio >= 2 - 1e-10
        enough = qualified & cheap & strict_gain
        lo_c, hi_c = percentiles(ratio[valid])
        row = dict(
            n=int(counts[0, 0]),
            calls=int(calls[0]),
            tolerance=tol,
            live_f1=100 * delivered[0, 0],
            mixture_f1=100 * equal[0],
            delta=gain[0],
            lo=lo,
            hi=hi,
            worst_loss=100 * quality[0],
            qualifies=int(qualified[0]),
            read_ratio=ratio[0],
            ratio_lo=lo_c,
            ratio_hi=hi_c,
            joint_observed=int(enough[0]),
            draws=len(valid) - 1,
            defined=int(valid.sum()) - 1,
        )
        for key, x in dict(
            quality=qualified, cheap=cheap, positive=strict_gain, joint=enough
        ).items():
            row[key] = int(x[1:][valid[1:]].sum())
        orig = recorded[tol]
        check(
            all(
                int(orig[k]) == row[k]
                for k in ("quality", "cheap", "positive", "joint", "joint_observed")
            )
        )
        check(np.isclose(float(orig["ratio"]), ratio[0], atol=1e-10, rtol=0))
        out.append(row)
    return out
