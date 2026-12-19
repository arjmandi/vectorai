"""Grade only after freezing marker access. Materialize the source view under both renderers."""

from time import perf_counter

import numpy as np

from src.clause_data import read
from src.hinge_plan import CASES, DISPLAYS, LIMITS, render
from src.marker_channel import features, forecast
from src.marker_plan import panels
from src.opinion_buy import order
from src.opinion_scores import columns

from .clean_fetch import array, overlap
from .common import write
from .hinge_order import read_orders, settings
from .marker_fit import MODEL, full_paid, stored
from .marker_inputs import cache
from .marker_replay import answer

SPLITS = ("clean", "official", "similar")
MAIN = "complete_16"
TARGETS = ("f1", "signed", "zoom", "c48", "c112", "c224", "many", "short", "possible", "words")


def draws(b, reps=5000, seed=7913):
    units = order(b.text)
    a = np.zeros((len(units), len(b)), "i")
    for j, g in enumerate(units):
        a[j, g] = 1
    assert (a.sum(0) == 1).all()
    return np.random.default_rng(seed).multinomial(len(a), [1.0 / len(a)] * len(a), reps) @ a


def parts(book):
    clean = np.array([r["clean"] for r in overlap(book)], bool)
    return dict(clean=clean, official=np.ones_like(clean), similar=~clean)


def eligible(b, ans):
    ids = np.repeat(np.arange(len(b)), np.diff(b.ptr))
    need = ans.tag != 0
    size = np.add.reduceat(ans.marked, b.ptr[:-1], axis=0)
    cost = np.add.reduceat(ans.marked * b.words[:, None], b.ptr[:-1], axis=0)
    possible = need[:, :, None] & (cost[:, :, None] <= np.array(LIMITS))
    if not np.array_equal(size > 0, need):
        raise ValueError("Incomplete requirement record")
    return ids, need, size, cost, possible


def decisions(b, ans, p, sign, tau, screen):
    """Report each decision on its appropriate denominator."""
    ids, need, size, cost, fit = eligible(b, ans)
    prediction = p >= tau
    hits = prediction & ans.marked
    polarity = hits & (ans.tag[ids] == sign)
    details = columns(b, ans, screen)
    complete = details["complete"] & need[:, :, None]
    if (complete & ~fit).any():
        raise ValueError("Covered an infeasible answer")

    def docs(a):
        return np.add.reduceat(a, b.ptr[:-1], axis=0).sum(1)

    def count(a):
        return a.reshape(len(b), -1).sum(1)

    den = docs(ans.marked) + docs(prediction)
    positive = count(need)
    masks = dict(many=size >= 2, short=size == 1)
    matched = complete.sum(1)
    stat = dict(
        f1=(2 * docs(hits), den),
        signed=(2 * docs(polarity), den),
        zoom=(count(complete), 3 * positive),
    )
    for j, k in enumerate(LIMITS):
        stat[f"c{k}"] = matched[:, j], positive
    for label, q in masks.items():
        stat[label] = count(complete & q[:, :, None]), 3 * count(q)
    stat["possible"] = count(complete), count(fit)
    stat["words"] = count(details["words"]), np.full(len(b), details["words"].shape[1] * 3)
    assert tuple(stat) == TARGETS
    return (
        np.column_stack([a[0] for a in stat.values()]),
        np.column_stack([a[1] for a in stat.values()]),
        complete,
    )


def aggregate(x, y, g):
    """The first row receives unit weights. All other rows are paired draws."""
    den = g @ y.astype(float)
    return np.divide(g @ x.astype(float), den, where=den > 0, out=np.full_like(den, np.nan))


def all_scores(b, ans, spec):
    windows = read_orders()
    prep = stored(cache("test"))
    groups = panels(b, prep, order(b.text))
    for label, request in windows.items():
        k, _, d = label.partition("_")
        request.verify(groups, 1 if not d else int(d), k == "single")
    m = stored(MODEL)
    raw = features(b, prep)
    pred = forecast(raw, m)
    signal = full_paid(b)
    prior = pred["plain"]
    for post in ("continuous", "binned"):
        all_ = answer(raw, m, pred, "plain", post, np.ones(len(signal), bool), signal)
        for label, request in windows.items():
            k, _, d = label.partition("_")
            if post == "binned" and (k not in CASES or d not in ("16", "")):
                continue
            seen = request.shown
            tau = spec["threshold"][post][k]
            ref = np.where(seen, all_, prior)
            supplied = answer(raw, m, pred, "plain", post, seen, np.where(seen, signal, np.nan))
            drift = np.max(np.abs(supplied - ref))
            if drift > 1e-10 or not np.array_equal(supplied >= tau, ref >= tau):
                raise ArithmeticError("Invisible response changed a decision")
            yield (
                label,
                post,
                supplied.reshape(ans.marked.shape),
                prep["sign"],
                tau,
                ref.reshape(ans.marked.shape),
                request.paid.sum(),
            )
    for name in ("laya", "single", "batch17"):
        p, t, tau = array(name, b, ans)
        if p.max() > 1.0 + 1e-6 or p.min() < -1e-6:
            raise ValueError("Expected public probabilities")
        yield name, "public", np.clip(p, 0.0, 1.0), t, tau, None, np.nan


def settings_key(spec):
    def config(k):
        a = spec[k]
        return a["rule"] + "_16", "continuous", a["render"]

    return config("selected"), config("earlier")


def paired(spec, pool):
    selected, earlier = settings_key(spec)
    main = MAIN, "continuous", "log"
    test = {
        ("none", "continuous", "log"),
        (spec["direct"] + "_16", "continuous", "log"),
        ("laya", "public", "log"),
        ("primary_16", "continuous", "log"),
    }
    assert len(test) == 4
    for part in ("clean", "official"):
        for (split, b), v in pool.items():
            if split != part:
                continue
            for kind, a in (("primary", main), ("selected", selected)):
                if a == b:
                    continue
                if (
                    kind == "selected"
                    and b not in test
                    and b
                    not in (
                        earlier,
                        main,
                        ("all", "continuous", selected[2]),
                        ("constant_16", "continuous", selected[2]),
                    )
                ):
                    continue
                q = pool[part, a]
                diff = q - v
                lo4, lo, hi, hi4 = np.nanquantile(
                    diff[1:], [0.00625, 0.025, 0.975, 0.99375], axis=0
                )
                for j, metric in enumerate(TARGETS):
                    adjust = (
                        part == "clean" and kind == "primary" and metric == "zoom" and b in test
                    )
                    yield dict(
                        part=part,
                        role=kind,
                        method=a[0],
                        display=a[2],
                        control=b[0],
                        alternative=b[2],
                        post=b[1],
                        metric=metric,
                        adjusted=adjust,
                        value=q[0, j],
                        base=v[0, j],
                        change=diff[0, j],
                        low=lo4[j] if adjust else lo[j],
                        high=hi4[j] if adjust else hi[j],
                        lo=lo[j],
                        hi=hi[j],
                        draws=np.isfinite(diff[1:, j]).sum(),
                    )


def run():
    start = perf_counter()
    spec = settings()
    b = read("test")
    ans = b.marks(release=True)
    split = parts(b)
    pool = {}
    g = np.vstack([np.ones(len(b)), draws(b)])
    groups = {key: g * inc for key, inc in split.items()}
    tables = []
    loss = []
    base = {}
    for name, post, p, t, tau, ref, paid in all_scores(b, ans, spec):
        for view in DISPLAYS:
            key = name, post, view
            shown = render(b, p, view)
            if ref is not None and not np.array_equal(p, ref):
                if not np.array_equal(shown, render(b, ref, view)):
                    raise ArithmeticError("Masked answer changed a view")
            x, y, complete = decisions(b, ans, p, t, tau, shown)
            free = render(b, p, view, False)
            other = np.add.reduceat(ans.marked[None] & ~free, b.ptr[:-1], axis=1) == 0
            direct = other.transpose(1, 2, 0) & (ans.tag != 0)[:, :, None]
            if not np.array_equal(free[-1], shown[-1]):
                raise ArithmeticError("Largest view changed unexpectedly")
            if view not in base:
                untouched = render(b, stored(cache("test"))["one_new"], view)
                base[view] = columns(b, ans, untouched)["complete"] & (ans.tag[:, :, None] != 0)
            for part, v in split.items():
                sample = aggregate(x, y, groups[part] if part != "similar" else groups[part][:1])
                z = dict(zip(TARGETS, sample[0], strict=True))
                if part != "similar":
                    pool[part, key] = sample
                diff = complete[v].astype(int) - base[view][v]
                disjoint = direct[v].sum()
                tables.append(
                    dict(
                        part=part,
                        name=name,
                        post=post,
                        display=view,
                        threshold=tau,
                        paid=paid,
                        mentioned=int(y[v, 3].sum()),
                        feasible=int(y[v, 8].sum()),
                        views=int(complete[v].sum()),
                        independent=int(disjoint),
                        gained=(diff > 0).sum(),
                        lost=(diff < 0).sum(),
                        drift=0.0 if ref is None else np.max(abs(p - ref)),
                        **z,
                    )
                )
                for j, budget in enumerate(LIMITS):
                    yes = complete[v, :, j]
                    no = direct[v, :, j]
                    loss.append(
                        dict(
                            part=part,
                            name=name,
                            post=post,
                            display=view,
                            budget=budget,
                            held=yes.sum(),
                            free=no.sum(),
                            lost=(~yes & no).sum(),
                            gained=(yes & ~no).sum(),
                            mentioned=int((ans.tag[v] != 0).sum()),
                            better=(diff[:, :, j] > 0).sum(),
                            worse=(diff[:, :, j] < 0).sum(),
                        )
                    )
        print(name, post, len(tables), round(perf_counter() - start, 1), flush=True)
    effects = list(paired(spec, pool))
    adj = [r for r in effects if r["adjusted"]]
    if len(adj) != 4:
        raise ArithmeticError("Missing simultaneous contrast")
    write("hinge_grade", tables)
    write("hinge_effects", effects)
    write("hinge_nesting", loss)
    for r in adj:
        print(r["control"], r["change"], r["low"], r["high"], flush=True)


if __name__ == "__main__":
    run()
