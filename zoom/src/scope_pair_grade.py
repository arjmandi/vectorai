"""Answer attribution and additive question-level measurements. Fixed scoring rules."""

from fractions import Fraction

import numpy as np

from .scope_pair import CONTROL, PRIMARY, TIMES, check
from .scope_pair_compact import ENERGY, METHODS, READERS

GROUPS = ("binary", "unknown", "unsupported", "stable")
SUBSETS = ("all", "required", *GROUPS)
PAIRS = ((0, 1), (0, 2), (1, 2))
EXTRA = ("cosine", "positive", "zero", "local_cosine", "local_positive", "local_zero")
AXES = (*ENERGY, *EXTRA)
DECISIONS = (
    "both",
    "right",
    "changed",
    "yes",
    "no",
    "unknown",
    "supported_flips",
    "wins",
    "ties",
    "near",
    "replay_answers",
    "replay_assignment",
    "exact_answers",
    "exact_assignment",
    "direct_answers",
    "direct_assignment",
    "orientation_correct",
    "direction_opposed",
    "direction_tied",
)
MEASURES = ("vector", "mass")
DIRECT = PRIMARY + "@direct"
GENERATED = PRIMARY + "@draw33"
ORDINARY = CONTROL + "@direct"
PRIMARY_TESTS = (("writer", DIRECT, ORDINARY), ("solver", GENERATED, DIRECT))
SEED = 681388
DRAWS = 10000


def group_ids(labels, change):
    check(labels.shape == (len(change), 2) and change.dtype == np.bool_)
    check(((labels >= -1) & (labels < 3)).all())
    supported = (labels >= 0).all(axis=1)
    check(np.all((labels[supported, 0] != labels[supported, 1]) == change[supported]))
    return np.select([~change, ~supported, (labels == 2).any(1)], [3, 2, 1], default=0)


def active(g, part):
    check(part in SUBSETS and ((g >= 0) & (g < len(GROUPS))).all())
    if part == "all":
        return np.ones(len(g), dtype=bool)
    if part == "required":
        return g != 3
    return g == GROUPS.index(part)


def directions(scores, labels, required, need_events):
    """Use the exact dyadic value of each stored score, then an exact interval sweep."""
    check(scores.shape == (2, len(labels), 3) and np.isfinite(scores).all())
    direction = np.zeros(len(labels), "i1")
    almost = np.zeros(len(labels), bool)
    event = [{} for _ in PAIRS]
    for i in np.flatnonzero(required):
        a, b = map(int, labels[i])
        check(min(a, b) >= 0 and a != b)
        u, v = (0, 1) if a < b else (1, 0)
        x, y = sorted((a, b))
        lo = Fraction(float(scores[u, i, y])) - Fraction(float(scores[u, i, x]))
        hi = Fraction(float(scores[v, i, y])) - Fraction(float(scores[v, i, x]))
        direction[i] = 1 if hi > lo else -1 if hi < lo else 0
        almost[i] = abs(hi - lo) <= Fraction(1, 10**10)
        if need_events and hi > lo:
            e = event[PAIRS.index((x, y))]
            e.setdefault(lo, [0, 0])[0] += 1
            e.setdefault(hi, [0, 0])[1] += 1
    return direction, almost, event


def interval_counts(events, n):
    out = np.zeros((len(PAIRS), 2 * n, 2), "u2")
    for j, d in enumerate(events):
        if d:
            out[j, : len(d)] = [d[k] for k in sorted(d)]
    return out


def bounds(event):
    """A low endpoint is closed and a high endpoint is open on the same axis."""
    check(event.ndim == 3 and event.shape[0] == len(PAIRS) and event.shape[-1] == 2)
    opened, closed = event.astype("i8").transpose(2, 0, 1)
    check((opened >= 0).all() and (closed >= 0).all())
    check(np.array_equal(opened.sum(1), closed.sum(1)))
    count = np.cumsum(opened - closed, axis=1)
    check((count >= 0).all() and np.all(count >= opened) and (count[:, -1] == 0).all())
    return count.max(axis=1)


def choices(scores, again, labels, group):
    """Both arrays are method, strength, side, question, (plain plus three answers)."""
    check(scores.shape == again.shape == (len(METHODS), len(TIMES), 2, len(group), 4))
    check(np.isfinite(scores).all() and np.isfinite(again).all())
    raw = scores[..., 1:]
    expected = again[..., 1:]
    y = raw.argmax(axis=-1)
    repeat = expected.argmax(axis=-1)
    required = group <= 1
    sign = np.empty(y.shape[:2] + (len(group),), "i1")
    events = {}
    out = np.zeros((*sign.shape[:2], len(DECISIONS), len(group)), "i4")
    for i, name in enumerate(METHODS):
        direct = METHODS.index(name.split("@")[0] + "@direct") if "@" in name else i
        check(direct <= i)
        for t in range(len(TIMES)):
            a = raw[i, t]
            q, near, event = directions(a, labels, required, True)
            sign[i, t] = q
            repeat_q, _, _ = directions(expected[i, t], labels, required, False)
            events[i, t] = interval_counts(event, len(group))
            z = y[i, t]
            ok = z == labels.T
            both = ok.all(0)
            check(not (both & (group == 2)).any() and np.all(q[both & required] == 1))
            relative = sign[0, t].astype(int) * q
            # The plain score is independent of the proposed ending, giving zero margin.
            p = scores[i, t, :, :, 0]
            check(np.array_equal(p[0] + p[1], p[1] + p[0]))
            out[i, t] = np.stack(
                [
                    both,
                    ok.sum(0),
                    z[0] != z[1],
                    *(np.sum(z == j, axis=0) for j in range(3)),
                    required,
                    q > 0,
                    (q == 0) & required,
                    near,
                    (repeat[i, t] != z).sum(0),
                    (repeat_q != q) & required,
                    (y[0, t] != z).sum(0),
                    (sign[0, t] != q) & required,
                    (y[direct, t] != z).sum(0),
                    (sign[direct, t] != q) & required,
                    (relative > 0) & required,
                    (relative < 0) & required,
                    (relative == 0) & required,
                ]
            )
            check(int(bounds(events[i, t]).sum()) >= int(both[required].sum()))
    return out, np.stack(
        [np.stack([events[i, t] for t in range(len(TIMES))]) for i in range(len(METHODS))]
    )


def enrich(data):
    """Aggregate over heads first. The across-question cosine is a separate calculation."""
    check(data.shape[:-1] == (len(READERS), len(TIMES), 2, len(ENERGY)) and np.isfinite(data).all())

    def x(key):
        return data[:, :, :, ENERGY.index(key)]

    def stats(r, d):
        denom = np.sqrt(r * x("magnitude"))
        cos = np.divide(d, denom, where=denom > 0, out=np.zeros_like(denom))
        check((np.abs(cos) <= 1.0 + 2.0e-8).all() and np.all(d[denom == 0] == 0.0))
        return np.clip(cos, -1, 1), d > 0, d == 0

    check(np.array_equal(x("magnitude")[0], x("difference")[0]))
    check(
        np.allclose(
            x("difference_error"),
            x("difference") + x("magnitude") - 2 * x("alignment"),
            atol=1.0e-10,
            rtol=2.0e-9,
        )
    )
    extra = (
        *stats(x("difference"), x("alignment")),
        *stats(x("magnitude")[1], x("isolation_alignment")),
    )
    return np.concatenate((data, np.stack(extra, axis=3)), axis=3)


def by_passage(owner, category, data):
    """Store anonymous sums on nonempty passage x category combinations."""
    _, source = np.unique(owner, return_inverse=True)
    tag = source * len(GROUPS) + category
    keys, index, count = np.unique(tag, return_inverse=True, return_counts=True)
    order = np.argsort(index, kind="stable")
    starts = np.r_[0, np.cumsum(count[:-1])]

    def pool(x):
        check(x.shape[-1] == len(index))
        return np.add.reduceat(x[..., order], starts, axis=-1)

    return dict(
        passage=keys // len(GROUPS),
        group=keys % len(GROUPS),
        size=count,
        **{k: pool(v) for k, v in data.items()},
    )


def validate(panel):
    check(set(panel) == {"passage", "group", "size", "counts", "events", "sums"})
    p, g, n = [panel[k] for k in ("passage", "group", "size")]
    a, e, f = [panel[k] for k in ("counts", "events", "sums")]
    check(p.shape == g.shape == n.shape and n.ndim == 1 and (n > 0).all())
    check(np.array_equal(np.unique(p), np.arange(p.max() + 1)))
    check((np.diff(len(GROUPS) * p + g) > 0).all())
    check(a.shape == (len(METHODS), 2, len(DECISIONS), len(p)))
    check(e.shape == (len(METHODS), 2, len(PAIRS), 2 * n.sum(), 2))
    check(f.shape == (len(READERS), 2, 2, len(AXES), len(p)))
    check(np.isfinite(f).all() and (a >= 0).all())

    def val(k):
        return a[:, :, DECISIONS.index(k)]

    check((val("supported_flips") == n * (g < 2)).all())
    check((val("wins") + val("ties") <= n * (g < 2)).all())
    check((val("yes") + val("no") + val("unknown") == 2 * n).all())
    check(
        (
            val("orientation_correct") + val("direction_opposed") + val("direction_tied")
            == n * (g < 2)
        ).all()
    )
    check((val("both") * 2 <= val("right")).all())
    check((val("both") <= (val("wins") + n * (g == 3))).all())
    check(np.all(val("both")[:, :, (g == 2)] == 0))
    check((val("near") >= val("ties")).all())
    check(np.array_equal(e[..., 0].sum(axis=(2, 3)), val("wins").sum(axis=-1)))
    check(np.allclose(f[:, :, :, AXES.index("difference")], f[0, :, :, AXES.index("difference")]))
    for i in range(len(METHODS)):
        for t in range(2):
            cap = bounds(e[i, t])
            check(
                int(val("both")[i, t, g == 0].sum())
                <= cap[0]
                <= int(val("wins")[i, t, g == 0].sum())
            )
            check(
                int(val("both")[i, t, g == 1].sum())
                <= sum(cap[1:])
                <= int(val("wins")[i, t, g == 1].sum())
            )
    return panel


def details(panel):
    validate(panel)
    p, g, n = [panel[k] for k in ("passage", "group", "size")]
    a, e, f = [panel[k] for k in ("counts", "events", "sums")]
    groups = []
    answers = []
    energy = []
    limits = []
    for part in SUBSETS:
        keep = active(g, part)
        number = int(n[keep].sum())
        if number == 0:
            continue
        groups.append(dict(subset=part, n=number, passages=len(np.unique(p[keep]))))
        totals = a[..., keep].sum(-1)
        full = f[..., keep].sum(-1)
        for i, k in enumerate(METHODS):
            for j, t in enumerate(TIMES):
                v = dict(method=k, strength=t, subset=part, n=number)
                c = {tag: int(u) for tag, u in zip(DECISIONS, totals[i, j], strict=True)}
                credit = c["wins"] + 0.5 * c["ties"]
                base = c["supported_flips"] * 0.5
                dist = part not in ("all", "stable")
                answers.append(
                    dict(
                        **v,
                        **c,
                        both_pct=100 * c["both"] / number,
                        accuracy_pct=50 * c["right"] / number,
                        assignment=credit if dist else "",
                        assignment_pct=100 * credit / number if dist else "",
                        plain_credit=base if dist else "",
                        plain_pct=100 * base / number if dist else "",
                    )
                )
                if part == "required":
                    cap = bounds(e[i, j])
                    limits.append(
                        dict(
                            **v,
                            both=c["both"],
                            wins=c["wins"],
                            binary=cap[0],
                            yes_unknown=cap[1],
                            no_unknown=cap[2],
                            upper=cap.sum(),
                        )
                    )
                if k not in READERS:
                    continue
                for m, stat in enumerate(MEASURES):
                    z = dict(zip(AXES, full[i, j, m], strict=True))
                    total = z["total"]
                    change = z["difference"]
                    estimate = z["magnitude"]
                    local = full[1, j, m, AXES.index("magnitude")]
                    check(min(total, change, local) > 0)

                    def pct(name, d, z=z):
                        return 100 * np.sqrt(z[name] / d)

                    def cosine(name, d, z=z, estimate=estimate):
                        return z[name] / np.sqrt(estimate * d) if estimate > 0 else 0.0

                    energy.append(
                        dict(
                            **v,
                            measure=stat,
                            error_pct=pct("absolute_error", total),
                            true_change_pct=np.sqrt(2 * change / total) * 100,
                            change_error_pct=pct("difference_error", change),
                            predicted_change_pct=pct("magnitude", change),
                            global_cosine=cosine("alignment", change),
                            question_cosine=z["cosine"] / number,
                            positive_pct=100 * z["positive"] / number,
                            zeros=int(z["zero"]),
                            local_pct=100 * np.sqrt(local / change),
                            local_error_pct=pct("isolation_error", local),
                            local_cosine=cosine("isolation_alignment", local),
                            local_question_cosine=z["local_cosine"] / number,
                            local_positive_pct=100 * z["local_positive"] / number,
                            local_zeros=int(z["local_zero"]),
                            solver_error_pct=pct("solver_absolute", total),
                            solver_change_pct=pct("solver_difference", change),
                        )
                    )
    return dict(groups=groups, answers=answers, energy=energy, limits=limits)


def weights(n, draws=DRAWS):
    """Resample all contributing passages together, even for subsets."""
    check(2 <= n and draws > 1)
    rng = np.random.default_rng(SEED)
    w = np.empty((draws + 1, n), "d")
    w[0] = 1.0
    for j in range(1, len(w), 500):
        dest = w[j : j + 500]
        dest[:] = rng.multinomial(n, np.full(n, 1.0 / n), size=len(dest))
    check((w.sum(axis=1) == n).all())
    return w


def distributions(panel, w, t, part):
    """Every statistic is recomputed on the pooled numerators of each draw."""
    p, g, n = [panel[k] for k in ("passage", "group", "size")]
    keep = active(g, part)

    def sm(x):
        check(x.shape[-1] == len(p) and x.ndim in (1, 2))
        a = np.zeros((w.shape[1], 1 if x.ndim == 1 else x.shape[0]), "d")
        np.add.at(a, p[keep], np.atleast_2d(x)[:, keep].T)
        return w @ a

    denom = sm(n)
    check((denom > 0).all())

    def count(k):
        return sm(panel["counts"][:, t, DECISIONS.index(k)])

    def sq(k, j):
        return sm(panel["sums"][:, t, j, AXES.index(k)])

    yield "both", METHODS, 100 * count("both") / denom, 1
    yield "changed", METHODS, 100 * count("changed") / denom, 1
    if part not in ("all", "stable"):
        base = 50 * count("supported_flips") / denom
        assign = (100 * count("wins") + 50 * count("ties")) / denom
        yield "assignment", METHODS, assign, 1
        yield "above_plain", METHODS, assign - base, 1
    for j, label in enumerate(MEASURES):
        yield (
            label + "_relative",
            READERS,
            100 * np.sqrt(sq("absolute_error", j) / sq("total", j)),
            -1,
        )
        yield (
            label + "_change",
            READERS,
            100 * np.sqrt(sq("difference_error", j) / sq("difference", j)),
            -1,
        )
        yield label + "_positive", READERS, 100 * sq("positive", j) / denom, 1
        yield label + "_local", READERS, 100 * sq("local_positive", j) / denom, 1


def labels_for(metric, part, t):
    return int(
        t == 1
        and (
            (metric == "vector_change" and part in ("all", "required"))
            or (metric == "assignment" and part == "required")
        )
    )


def intervals(panel, draws=DRAWS):
    validate(panel)
    w = weights(int(panel["passage"].max()) + 1, draws)
    results, comparisons = [], []
    for part in ("all", "required", "binary", "unknown", "stable"):
        for j, t in enumerate(TIMES):
            for metric, methods, x, sign in distributions(panel, w, j, part):
                check(x.shape == (draws + 1, len(methods)) and np.isfinite(x).all())
                tag = dict(strength=t, subset=part, metric=metric, draws=draws)
                low, high = np.quantile(x[1:], [0.025, 0.975], axis=0)
                for i, method in enumerate(methods):
                    results.append(dict(**tag, method=method, pct=x[0, i], lo=low[i], hi=high[i]))
                tests = [
                    *PRIMARY_TESTS,
                    ("reference", DIRECT, "exact"),
                    ("refine_2", GENERATED, PRIMARY + "@draw2"),
                    ("refine_33", PRIMARY + "@draw65537", GENERATED),
                    ("more", DIRECT, "fixed_more256@direct"),
                    ("endpoint", DIRECT, "fixed_tangent256@direct"),
                    ("selected", "field256@direct", "direct256@direct"),
                    ("local", "isolated", "exact"),
                ]
                if methods == METHODS:
                    tests.extend([("mean", "exact", "centroid"), ("nearest", "exact", "passage")])
                for name, first, second in tests:
                    i = methods.index(first)
                    r = methods.index(second)
                    z = sign * (x[:, i] - x[:, r])
                    a, b = np.quantile(z[1:], [0.025, 0.975])
                    primary = int(name in ("solver", "writer")) * labels_for(metric, part, t)
                    left, right = (
                        np.quantile(z[1:], [0.025 / 6, 1 - 0.025 / 6]) if primary else ("", "")
                    )
                    comparisons.append(
                        dict(
                            **tag,
                            contrast=name,
                            first=first,
                            second=second,
                            scale="first_less_second" if sign == 1 else "error_saved",
                            first_pct=x[0, i],
                            second_pct=x[0, r],
                            effect=z[0],
                            lo=a,
                            hi=b,
                            primary=primary,
                            family_lo=left,
                            family_hi=right,
                            positive=int((z[1:] > 0).sum()),
                        )
                    )
    check(sum(r["primary"] for r in comparisons) == 6)
    return dict(intervals=results, effects=comparisons)
