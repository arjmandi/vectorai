"""Paired comparison of transferable word budgets under fixed probability tables."""

from time import perf_counter

import numpy as np

from src.clause_data import read
from src.elastic import CHECK, DIRECT, LIMITS, display
from src.hinge_plan import render
from src.marker_channel import features, forecast
from src.marker_plan import panels
from src.opinion_buy import order

from .clean_fetch import array
from .common import write
from .elastic_select import MAIN, selected
from .hinge_grade import draws, parts
from .hinge_order import read_orders, settings
from .marker_fit import MODEL, full_paid, stored
from .marker_inputs import cache
from .marker_replay import answer

READERS = (MAIN, "none", "primary_16", "constant_16", "all", "laya", "batch17")
METRICS = (
    "coverage",
    "small",
    "medium",
    "large",
    "single",
    "several",
    "fit",
    "beyond",
    "empty",
    "never",
    "shown_silent",
    "words",
    "signed",
)
RULES = ("fixed", "elastic", "independent", *DIRECT, *CHECK)


def inputs(b, a, names=READERS):
    data = stored(cache("test"))
    g = panels(b, data, order(b.text))
    raw = features(b, data)
    model = stored(MODEL)
    forecasts = forecast(raw, model)
    perms = read_orders()
    spec = settings()
    signal = full_paid(b)
    for k in names:
        if k in ("laya", "batch17"):
            p, t, tau = array(k, b, a)
            yield k, np.clip(p, 0, 1), t, tau
        else:
            policy, _, d = k.partition("_")
            schedule = perms[k]
            schedule.verify(g, int(d or 1), False)
            masked = np.where(schedule.shown, signal, np.nan)
            p = answer(raw, model, forecasts, "plain", "continuous", schedule.shown, masked)
            yield (
                k,
                p.reshape(a.marked.shape),
                data["sign"],
                spec["threshold"]["continuous"][policy],
            )


def ideal(weight, cap, budget):
    """Count complete statements if handed every exact source address."""
    affordable = np.where((weight > 0) & (weight <= cap), weight, 10**9)
    prefix = np.sort(affordable, axis=1).cumsum(axis=1)
    return (prefix <= budget[:, None]).sum(1)


def facts(b, a, mask, t):
    def group(v):
        return np.add.reduceat(v, b.ptr[:-1], axis=1).transpose(1, 2, 0)

    def count(z):
        return z.reshape(len(b), -1).sum(1)

    marked = a.marked
    n = np.add.reduceat(marked, b.ptr[:-1], axis=0)
    need = n > 0
    req = np.add.reduceat(b.words[:, None] * marked, b.ptr[:-1], axis=0)
    yes = need[:, :, None]
    missing = group(marked[None] & ~mask)
    hit = (missing == 0) & yes
    if not np.array_equal(need, a.tag != 0):
        raise ValueError("Check mentioned labels")
    words = group(mask * b.words[None, :, None])
    sign = t == np.repeat(a.tag, np.diff(b.ptr), axis=0)
    accurate = group((marked & ~sign)[None]) == 0
    ok = req[:, :, None] <= LIMITS[None, None, :]
    if np.any(hit & (words < req[:, :, None])):
        raise AssertionError("Impossible display")
    n0 = count(need)
    total = 3 * n0
    stats = dict(coverage=(count(hit), total))
    for j, k in enumerate(METRICS[1:4]):
        stats[k] = (count(hit[:, :, j]), n0)
    for k, z in (("single", n == 1), ("several", n >= 2)):
        stats[k] = (count(hit & z[:, :, None]), 3 * count(z))
    stats.update(
        fit=(count(hit & ok), count(yes & ok)),
        beyond=(count(hit & ~ok), count(yes & ~ok)),
        empty=(count(yes & (words == 0)), total),
        never=(count(need & (words[:, :, -1] == 0)), n0),
        shown_silent=(count((~yes) & (words > 0)), 3 * count(~need)),
        words=(count(words), np.full(len(b), 3 * n.shape[1])),
        signed=(count(hit & accurate), total),
    )
    if tuple(stats) != METRICS:
        raise ArithmeticError("Unknown metric")
    x = np.column_stack([pair[0] for pair in stats.values()])
    y = np.column_stack([pair[1] for pair in stats.values()])
    return x, y, hit, words, req


def risk(b, p, z):
    log = np.log1p(-np.minimum(p, np.nextafter(1.0, 0.0)))
    base = np.exp(np.add.reduceat(log, b.ptr[:-1], axis=0))
    omitted = np.add.reduceat(log[None] * (~z), b.ptr[:-1], axis=1)
    return (np.exp(omitted) - base[None]).sum(2).T


def computed(b, a, p, t, methods, lists, part, draw, reader):
    x0, y0, base, fees, qty = facts(b, a, lists["fixed"], t)
    cash = fees.sum(1)
    hard = np.array(LIMITS) * 4
    ceiling = np.column_stack([ideal(qty, h, cash[:, j]) for j, h in enumerate(hard)])
    masks = qty > 0
    result = []
    records = []
    pool = {}
    shapes = []
    for rule in methods:
        v = lists[rule]
        x, y, hit, words, _ = facts(b, a, v, t)
        shared = words.sum(1)
        if (shared > cash).any():
            raise ArithmeticError("Shared cost exceeded")
        if rule != "wide" and (np.any(words > hard) or np.any(hit.sum(1) > ceiling)):
            raise ArithmeticError("Local guard or upper bound exceeded")
        removed = np.add.reduceat((v[:-1] & ~v[1:]).astype(int), b.ptr[:-1], axis=1)
        if rule != "independent" and removed.any():
            raise ArithmeticError("Quotation retracted")
        if rule == "reserve" and ((fees[:, :, 0] > 0) & (words[:, :, 0] == 0)).any():
            raise AssertionError("Missing protected answer")
        prediction = risk(b, p, v)
        for group, inc in part.items():
            n = x[inc].sum(0)
            d = y[inc].sum(0)
            avg = n / d
            if group != "similar":
                table = draw * inc
                num = table @ x.astype(float)
                den = table @ y.astype(float)
                spread = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
                pool[group, rule] = np.vstack([avg, spread])
            gain = (hit[inc] & ~base[inc]).sum()
            drop = (base[inc] & ~hit[inc]).sum()
            result.append(
                dict(
                    reader=reader,
                    split=group,
                    rule=rule,
                    docs=inc.sum(),
                    mentioned=d[1],
                    views=n[0],
                    max_possible=ceiling[inc].sum(),
                    better=gain,
                    worse=drop,
                    fit_views=n[6],
                    beyond_views=n[7],
                    infeasible=d[7],
                    blanks=n[8],
                    last_blank=n[9],
                    retracted=removed[:, inc].sum(),
                    paid=shared[inc].sum(),
                    permitted=cash[inc].sum(),
                    widest=words[inc].max(),
                    predicted=prediction[inc].sum() / d[0],
                    **dict(zip(METRICS, avg, strict=True)),
                )
            )
            for h, budget in enumerate(LIMITS):
                support = masks[inc]
                actual = words[inc, :, h]
                shown = hit[inc, :, h]
                old = base[inc, :, h]
                local = qty[inc] <= budget
                shapes.append(
                    dict(
                        reader=reader,
                        split=group,
                        rule=rule,
                        level=budget,
                        n=support.sum(),
                        hit=shown.sum(),
                        fixed_upper=(local & support).sum(),
                        shared_upper=ceiling[inc, h].sum(),
                        better=(shown & ~old).sum(),
                        worse=(old & ~shown).sum(),
                        beyond=(shown & ~local).sum(),
                        blanks=((actual == 0) & support).sum(),
                        silent_display=((actual > 0) & ~support).sum(),
                        budget=cash[inc, h].sum(),
                        spent=actual.sum(),
                        silent_words=actual[~support].sum(),
                        max_words=actual.max(),
                        more=((actual > budget) & support).sum(),
                        median=np.median(actual[support]),
                        q90=np.quantile(actual[support], 0.90),
                        mean=actual.mean(),
                        coverage=shown.sum() / support.sum(),
                        titles_better=(shown.sum(1) > old.sum(1)).sum(),
                        titles_worse=(shown.sum(1) < old.sum(1)).sum(),
                    )
                )
        for i in range(len(b)):
            records.append(
                dict(
                    reader=reader,
                    rule=rule,
                    doc=i,
                    clean=part["clean"][i],
                    hit=hit[i].sum(),
                    n=masks[i].sum(),
                    small=hit[i].sum(0)[0],
                    size=shared[i].sum(),
                    predicted=prediction[i].sum(),
                    blanks=x[i, 8],
                )
            )
    return result, records, pool, shapes


def paired(pool, spec, reader):
    for (group, method), rows in pool.items():
        anchors = ["elastic"]
        if reader == MAIN and method in ("fixed", "elastic", spec["best"]):
            anchors += ["reserve", spec["best"], "round"]
        for key in anchors:
            if key == method or (group, key) not in pool:
                continue
            main = pool[group, key]
            diff = main - rows
            lo2, lo, hi, hi2 = np.nanquantile(diff[1:], [0.0125, 0.025, 0.975, 0.9875], axis=0)
            for i, k in enumerate(METRICS):
                flag = (
                    reader == MAIN
                    and group == "clean"
                    and k == "coverage"
                    and key == "elastic"
                    and method in ("fixed", spec["best"])
                )
                yield dict(
                    reader=reader,
                    split=group,
                    rule=key,
                    control=method,
                    metric=k,
                    primary=flag,
                    estimate=main[0, i],
                    base=rows[0, i],
                    change=diff[0, i],
                    lo=lo2[i] if flag else lo[i],
                    hi=hi2[i] if flag else hi[i],
                    nominal_lo=lo[i],
                    nominal_hi=hi[i],
                    count=np.isfinite(diff[1:, i]).sum(),
                )


def grade():
    begin = perf_counter()
    b = read("test")
    a = b.marks(release=True)
    split = parts(b)
    draw = draws(b, seed=8270)
    spec = selected()
    scores, docs, effects, widths, operations = [], [], [], [], []
    for k, p, t, _ in inputs(b, a):
        methods = (
            RULES
            if k == MAIN
            else tuple(dict.fromkeys(["fixed", "elastic", "reserve", spec["best"], spec["linear"]]))
        )
        masks, ledger = display(b, p, methods, spec["profiles"], True)
        np.testing.assert_array_equal(masks["fixed"], render(b, p, "log"))
        report, records, cache, figures = computed(b, a, p, t, methods, masks, split, draw, k)
        scores.extend(report)
        docs.extend(records)
        effects.extend(paired(cache, spec, k))
        widths.extend(figures)
        operations.extend(dict(reader=k, **r) for r in ledger)
        print(k, len(scores), round(perf_counter() - begin, 3), flush=True)
    primary = [r for r in effects if r["primary"]]
    if len(primary) != 2:
        raise ArithmeticError("Missing primary comparison")
    for r in primary:
        print(r["control"], r["change"], r["lo"], r["hi"], flush=True)
    for k, records in [
        ("scores", scores),
        ("docs", docs),
        ("effects", effects),
        ("levels", widths),
        ("work", operations),
    ]:
        write("elastic_" + k, records)


if __name__ == "__main__":
    grade()
