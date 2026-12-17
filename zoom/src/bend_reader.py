"""Independent checks for single settings and for whole intervals. No source text."""

import numpy as np

from .bend import DEPTH, DIM, PIECES, RANK, STEPS, Curve
from .native import extension
from .orient import stop
from .orient_compare import audit as first_audit
from .portrait import ensure

RASTERS = (65, 257, 1025)
LEVELS = tuple(range(5))


def first(curve, old, controls, t, z):
    c = extension("bend")
    q = extension("orient")
    b, p = curve
    return {
        "adaptive": lambda: c.point(t, z, b, p, True),
        "fixed": lambda: c.point(t, z, b, p, False),
        "analytic": lambda: q.adaptive(t, z, old["adaptive"], True),
        "double8": lambda: q.unit8(t, z, old["unit8"]),
        **{k: lambda v=v: c.direct(t, z, v) for k, v in controls.items()},
        **{"matrix" + k[4:]: lambda v=v: matrix(t, z, v) for k, v in controls.items()},
    }


def matrix(t, z, v):
    """The unverified comparison can batch all questions about the same book."""
    n, k, _ = v.shape
    values = z.astype("f") @ v.reshape(-1, DIM).T
    if k == 1:
        return values
    w = np.polynomial.chebyshev.chebvander(t * 0.5 - 1, k - 1)
    return np.einsum("ik,ijk->ij", w, values.reshape(len(z), n, k))


def point_check(curve, old, controls, t, z, truth):
    values, lo, hi = (
        np.stack(x, axis=1)
        for x in zip(*(Curve(v, p).depths(t, z) for v, p in zip(*curve, strict=True)), strict=True)
    )
    excess = np.maximum(0, np.maximum(lo - truth[:, :, None], truth[:, :, None] - hi)).max(
        axis=(1, 2)
    )
    ensure(excess.max() < 1.0e-12)
    live, reads, depth, _ = stop(lo, hi)
    analytic = first_audit(old["adaptive"], t, z, truth, "adaptive")
    sample = first_audit(old["unit8"], t, z, truth, "unit8")
    n = truth.shape[1]
    direct = {}
    for k, data in controls.items():
        step = np.polynomial.chebyshev.chebvander(t * 0.5 - 1, data.shape[1] - 1)
        dense = (z @ data.reshape(-1, DIM).T).reshape(len(z), n, -1)
        direct[k[4:]] = np.einsum("ik,ijk->ij", step, dense)
    methods = first(curve, old, controls, t, z)
    results = {}
    for name, run in methods.items():
        out = run()
        possible = np.ones(truth.shape, dtype=bool)
        paid = np.zeros(len(t), int)
        level = np.zeros(len(t), int)
        eligible = name in ("adaptive", "fixed", "analytic")
        if eligible:
            possible, bill, score = out
            paid, level = bill.T
            if name == "analytic":
                ensure(
                    np.array_equal(possible, analytic["active"])
                    and np.array_equal(paid, analytic["bill"])
                    and np.array_equal(level, analytic["depth"])
                )
                reference = analytic["scores"]
                # Early exit scores need not match all six projections.
                gap = analytic["noise"]
            else:
                if name == "adaptive":
                    ensure(
                        np.array_equal(possible, live)
                        and np.array_equal(paid, reads)
                        and np.array_equal(level, depth)
                    )
                else:
                    sure = hi[:, :, -1] >= lo[:, :, -1].max(1, keepdims=True)
                    ensure(
                        np.array_equal(possible, sure)
                        and (paid == RANK * n).all()
                        and (level == RANK).all()
                    )
                reference = values[np.arange(len(t)), :, level - 1]
                gap = np.max(abs(score - reference) * possible, axis=1)
            ensure((gap < 1.0e-8).all() and np.all(possible[truth == truth.max(1, keepdims=True)]))
        elif name == "double8":
            score = out[1]
            level[:] = 8
            paid[:] = 8 * n
            gap = np.max(abs(score - sample["scores"]), axis=1)
        else:
            score = out
            label = name.removeprefix("unit").removeprefix("matrix")
            level[:] = int(label)
            paid[:] = int(label) * n
            gap = np.max(abs(score - direct[label]), axis=1)
        ensure((gap < 2.0e-5).all() and np.isfinite(score).all())
        selected = np.where(possible, score, -np.inf)
        chosen = selected.argmax(1)
        certified = (possible.sum(1) == 1) & eligible
        ensure(not np.any(certified & (chosen != truth.argmax(1))))
        results[name] = dict(
            winner=chosen,
            certified=certified,
            remaining=possible.sum(1),
            reads=paid,
            depth=level,
            noise=gap,
            score=score,
            error=np.max(abs(score - truth) * possible, axis=1),
            excess=excess if name in ("adaptive", "fixed") else np.zeros(len(t)),
        )
    return results, methods


def read(method, x):
    if method in ("adaptive", "fixed", "analytic"):
        return np.where(x[0], x[2], -np.inf).argmax(1)
    if method == "double8":
        return x[1].argmax(1)
    return x.argmax(1)


def labels(rows, ticks):
    ensure(len(rows) > 0 and np.all((ticks >= 0) & (ticks <= STEPS)))
    return rows[np.minimum(len(rows) - 1, np.searchsorted(rows[:, 1], ticks, side="right")), 2]


def changes(winners):
    safe = winners[winners >= 0]
    return int(np.count_nonzero(safe[1:] != safe[:-1]))


def verify_rows(rows, n, limit):
    lo, hi, winner, live, depth = rows.T
    ensure(
        lo[0] == 0
        and hi[-1] == STEPS
        and np.array_equal(lo[1:], hi[:-1])
        and (lo < hi).all()
        and (depth >= 0).all()
        and (depth <= limit).all()
        and ((hi - lo) == (1 << (DEPTH - depth))).all()
        and (lo % (hi - lo) == 0).all()
        and (live >= 1).all()
        and (live <= n).all()
        and (winner >= -1).all()
        and (winner < n).all()
        and np.array_equal(winner >= 0, live == 1)
        and np.all((winner >= 0) | (depth == limit))
    )


def replay_probes(rows, ticks, truth):
    """Test both sides of any closed subinterval containing a probe on a boundary."""
    indices = np.searchsorted(rows[:, 0], ticks, side="right") - 1
    other = np.searchsorted(rows[:, 1], ticks, side="left")
    ensure((indices >= 0).all() and (indices < len(rows)).all() and (other < len(rows)).all())
    count = 0
    for where, keep in ((indices, np.ones_like(ticks, bool)), (other, indices != other)):
        value = rows[where, 2]
        tested = (value >= 0) & keep
        count += int(tested.sum())
        ensure(np.array_equal(value[tested], truth[tested]))
    return count


def midpoint_checks(chapters, z, ptr, leaves):
    """Group identical dyadic midpoints across queries to reuse reference calculations."""
    owners = np.repeat(np.arange(len(z)), np.diff(ptr))
    ticks, index = np.unique(leaves[:, 0] + leaves[:, 1], return_inverse=True)
    target = np.empty(len(owners), int)
    for start in range(0, len(ticks), 64):
        t = ticks[start : start + 64] * (2.0 / STEPS)
        pick = (index >= start) & (index < start + len(t))
        subset = z[owners[pick]]
        scores = np.column_stack(
            [np.einsum("ij,ij->i", c.full(t)[index[pick] - start], subset) for c in chapters]
        )
        target[pick] = scores.argmax(1)
    confirmed = leaves[:, 2] >= 0
    ensure(np.all(leaves[confirmed, 2] == target[confirmed]))
    return target


def paths(curve, controls, z, limit=DEPTH):
    b, p = curve
    core = extension("bend")
    main = core.path(z, b, p, limit, True)
    options = {"curve": lambda: core.path(z, b, p, limit, True)}
    for d in LEVELS:
        options[f"even{d}"] = lambda d=d: core.path(z, b, p, d, False)
        options[f"split{d}"] = lambda d=d: core.path(z, b, p, d, True)
    for m in RASTERS:
        options[f"raster{m}"] = lambda m=m: core.raster(m, z, controls["unit11"])
        options[f"lookup{m}"] = lambda m=m: core.lookup(m, main[0], main[1])
    return main, options


def measure_raster(truth, sampled, curve):
    """Compare nearest sample cells and the mathematically labelled subintervals."""
    n = len(sampled) - 1
    ensure(STEPS % (2 * n) == 0)
    # Every interval boundary lies on this integer partition. Use exact cell lengths.
    tick = np.arange(STEPS, dtype="i")
    step = STEPS // n
    close = sampled[(tick + step // 2) // step]
    support = labels(curve, tick)
    known = support >= 0
    probes = truth >= 0
    wrong = int(np.count_nonzero(known & (close != support)))
    return dict(
        switches=changes(sampled),
        different=int(np.count_nonzero(probes & (truth != sampled))),
        compared=int(np.count_nonzero(probes)),
        wrong=wrong,
        unknown=STEPS - int(known.sum()),
    )


def path_check(curve, controls, chapters, z, t, truth, limit=DEPTH):
    main, methods = paths(curve, controls, z, limit)
    ptr, leaf, count = main
    ensure(len(ptr) == len(z) + 1 and ptr[0] == 0 and ptr[-1] == len(leaf))
    rows = [leaf[a:b] for a, b in zip(ptr[:-1], ptr[1:], strict=True)]
    for v in rows:
        verify_rows(v, len(chapters), limit)
    mids = midpoint_checks(chapters, z, ptr, leaf)
    fixed = np.linspace(0, 4, 65)
    exact = np.stack([z @ c.full(fixed).T for c in chapters], axis=-1).argmax(2)
    checks = []
    for i, cell in enumerate(rows):
        grid = replay_probes(cell, fixed * (STEPS / 4), exact[i])
        single = replay_probes(cell, t[i : i + 1] * (STEPS / 4), truth[i : i + 1].argmax(1))
        checks.append((grid, single))
    output = {"curve": main}
    for name, run in methods.items():
        if name == "curve":
            continue
        data = run()
        if name.startswith(("even", "split")):
            d = int(name[-1])
            idx, part, work = data
            for i, (a, b) in enumerate(zip(idx[:-1], idx[1:], strict=True)):
                cells = part[a:b]
                verify_rows(cells, len(chapters), d)
                replay_probes(cells, fixed * (STEPS / 4), exact[i])
                if name.startswith("even"):
                    ensure((cells[:, 4] == d).all() and len(cells) == PIECES << d)
                else:
                    keep = rows[i]
                    expected = keep[(keep[:, 4] <= d) & (keep[:, 2] >= 0)]
                    ensure(np.array_equal(expected, cells[cells[:, 2] >= 0]))
                    ensure(np.array_equal(count[i, : d + 1], work[i]))
        elif name.startswith("lookup"):
            size = int(name[6:])
            probes = np.linspace(0, STEPS, size)
            expected = np.stack([labels(v, probes) for v in rows])
            ensure(np.array_equal(data, expected))
        else:
            ensure(name.startswith("raster") and data.shape == (len(z), int(name[6:])))
        output[name] = data
    return output, methods, np.array(checks), mids, exact
