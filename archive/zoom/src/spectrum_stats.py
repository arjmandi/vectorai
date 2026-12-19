"""Static lotteries, hindsight limits and uncertainty conditional on a paid audit."""

import numpy as np

from .frontier import upper
from .shelves_grade import resamples, titles
from .spectrum_audit import DEPTHS, PRIMARY, RULES, SAMPLE, depths, draw, rank
from .spectrum_live import BASIC, FIXED, MAIN, MENU, OLD, QUEUE, STATIC, WORKS
from .spectrum_reader import CUT, DEPTH, TARGET
from .vertex_score import group, indices

N = 20000
FIXED_PLANS = (*OLD, *BASIC, *STATIC, *FIXED)
REPEATS = 2048


def whole_weights(book):
    _, index, count = np.unique(group(book), return_inverse=True, return_counts=True)
    return 1.0 / (len(count) * count[index])


def hindsight(last, weight, success):
    """Minimum mean depth with full knowledge of last ranks, allowing fractional ties."""
    if (
        last.ndim != 1
        or not last.size
        or last.shape != weight.shape
        or last.min() < CUT
        or last.max() > DEPTH
        or not np.isfinite(weight).all()
        or not np.isclose(weight.sum(), 1.0)
        or weight.min() <= 0
        or not 0 <= success <= 1 + 1e-12
    ):
        raise ValueError("Check depths, normalized masses and requested agreement")
    v = np.argsort(last)
    cumulative = np.r_[0.0, np.cumsum(weight[v])]
    used = np.minimum(np.maximum(0.0, success - cumulative[:-1]), weight[v])
    return CUT + used @ (last[v] - CUT)


def uncertainty(book, score, n=N):
    idx, sizes = indices(book, np.ones(len(book), bool))
    vals = titles(score[idx], sizes)
    m = len(sizes)
    w = np.vstack((np.full(m, 1.0 / m), resamples(np.random.default_rng(90610), "title", sizes, n)))
    return (w @ vals.reshape(m, -1)).reshape(n + 1, *vals.shape[1:]), w


def comparisons(values, names, fields, prior):
    wanted = [(a, prior[0], k) for a in (TARGET, MAIN) for k in ("hit", "complete")]
    wanted.extend((a, b, "seconds") for a in (TARGET, MAIN) for b in FIXED_PLANS if a != b)
    family = len(wanted)
    extra = [
        (a, b, f)
        for a in (TARGET, MAIN)
        for b in (*prior[1:], *FIXED_PLANS)
        for f in ("hit", "complete")
        if a != b
    ]
    extra.extend(
        (MAIN, b, f)
        for b in (*QUEUE[1:], *WORKS)
        for f in ("hit", "complete", "exact", "seconds", "depth")
    )
    result = []
    for j, (a, b, f) in enumerate(wanted + extra):
        v, w = [values[:, names.index(method), fields.index(f)] for method in (a, b)]
        z = w / v if f in ("seconds", "depth") else v - w
        if not np.isfinite(z).all():
            raise ArithmeticError("Incomplete contrast")
        lo, hi, left, right = np.quantile(z[1:], [0.025, 0.975, 0.025 / family, 1 - 0.025 / family])
        result.append(
            dict(
                name=a,
                against=b,
                stat=f,
                estimate=z[0],
                low=lo,
                high=hi,
                family=family if j < family else "",
                adjusted_low=left if j < family else "",
                adjusted_high=right if j < family else "",
            )
        )
    return result


def controls(results, weights, book, last, names, fields):
    """Only the timing of the fixed menu has been measured. Integer depths use counts."""
    rows = []
    prices = []
    fixed = [names.index(a) for a in FIXED]
    extended = fixed + [names.index(TARGET)]
    whole = [names.index(a) for a in FIXED_PLANS]
    idx, sizes = indices(book, np.ones(len(book), bool))
    integer = np.arange(CUT, DEPTH + 1)
    rates = weights @ titles((last[idx, None] <= integer).astype(float), sizes)
    np.clip(rates, 0.0, 1.0, out=rates)
    np.testing.assert_allclose(
        rates[:, np.asarray(DEPTHS) - CUT], results[:, fixed, fields.index("exact")], atol=1e-12
    )
    stages = np.broadcast_to(integer.astype(float), rates.shape)
    methods = (MAIN, *WORKS, *QUEUE[1:])
    for name in methods:
        v = results[:, names.index(name)]
        for cost, metric, controls, key in [
            ("depth", "exact", fixed, "fixed"),
            ("depth", "exact", None, "integer"),
            ("depth", "hit", fixed, "fixed"),
            ("depth", "complete", fixed, "fixed"),
            *(
                ("seconds", f, subset, g)
                for f in ("exact", "hit", "complete")
                for subset, g in ((extended, "fixed"), (whole, "all"))
            ),
        ]:
            cap = v[:, fields.index(cost)]
            actual = v[:, fields.index(metric)]
            if controls is None:
                x, y = stages, rates
                labels = list(map(str, integer))
            else:
                x = results[:, controls, fields.index(cost)]
                y = results[:, controls, fields.index(metric)]
                labels = [names[j] for j in controls]
            # Do not silently fund a policy that exceeds the cap.
            good = cap >= x.min(1) - 1e-12
            fitted = upper(x, y, np.maximum(cap, x.min(1))[:, None])
            z = actual - fitted.value[:, 0]
            accepted = z[1:][good[1:]]
            ci = np.quantile(accepted, [0.025, 0.975]) if len(accepted) > 0 else ("", "")
            rows.append(
                dict(
                    name=name,
                    menu=key,
                    budget=cost,
                    metric=metric,
                    limit=cap[0],
                    actual=actual[0],
                    feasible=int(good[0]),
                    draws=len(accepted),
                    best=fitted.value[0, 0] if good[0] else "",
                    gain=z[0] if good[0] else "",
                    low=ci[0],
                    high=ci[1],
                    left=labels[fitted.left[0, 0]] if good[0] else "",
                    right=labels[fitted.right[0, 0]] if good[0] else "",
                    weight=fitted.weight[0, 0] if good[0] else "",
                )
            )
            if cost == "depth" and metric == "exact":
                loss = np.maximum(0.0, 1.0 - y)
                target = np.maximum(0.0, 1.0 - actual)
                mix = upper(loss, -x, np.maximum(loss.min(1), target)[:, None])
                required = -mix.value[:, 0]
                ratio = required / cap
                lo, hi = np.quantile(ratio[1:], [0.025, 0.975])
                prices.append(
                    dict(
                        name=name,
                        menu=key,
                        exact=actual[0],
                        actual=cap[0],
                        minimum=required[0],
                        ratio=ratio[0],
                        low=lo,
                        high=hi,
                        left=labels[mix.left[0, 0]],
                        right=labels[mix.right[0, 0]],
                        weight=mix.weight[0, 0],
                        oracle=hindsight(last, whole_weights(book), actual[0]),
                    )
                )
    return rows, prices


def audit_repetitions(tab, repeats=REPEATS):
    """The preselected score alone. Each new sample pays for all distinct audit calls."""
    rng = np.random.default_rng(381605)
    j = RULES.index(PRIMARY)
    work = tab["book"]
    weight = whole_weights(work)
    k = rank()
    n = len(work)
    z = tab["z"][:, j]
    observed = tab["stop"][:, j]
    rows = np.empty((repeats, 5))
    for t in range(repeats):
        ids = draw(work, rng)
        threshold = np.partition(z[ids], k - 1)[k - 1]
        paid = depths(observed, threshold)
        paid[ids] = DEPTH
        bad = paid < tab["last"]
        missed = z > threshold
        missed[ids] = False
        if not np.array_equal(bad, missed):
            raise ArithmeticError("Last error did not reproduce online halting")
        rows[t] = (
            len(np.unique(ids)),
            np.count_nonzero(bad),
            weight @ bad,
            weight @ paid,
            paid.sum() / n,
        )
    for i, name in enumerate(("unique", "count", "risk", "mean_depth", "arrival_depth")):
        v = rows[:, i]
        yield dict(
            metric=name,
            repeats=repeats,
            draws=SAMPLE,
            mean=v.mean(),
            minimum=v.min(),
            p025=np.quantile(v, 0.025),
            median=np.median(v),
            p975=np.quantile(v, 0.975),
            maximum=v.max(),
            above_five_percent=int(np.sum(v > 0.05 + 1.0e-12)) if name == "risk" else "",
        )


def report(a, t, score, names, fields, prior, n=N, repeats=REPEATS):
    if not np.array_equal(a["books"], t["book"]) or score.shape != (
        len(t["last"]),
        len(names),
        len(fields),
    ):
        raise ValueError("Missing or reordered arrivals")
    for k in MENU:
        if k not in names:
            raise ValueError("Missing time or ranking")
    values, w = uncertainty(t["book"], score, n)
    rows = comparisons(values, names, fields, prior)
    mix, laws = controls(values, w, t["book"], t["last"], names, fields)
    return dict(paired=rows, mixtures=mix, limits=laws, repeats=list(audit_repetitions(t, repeats)))
