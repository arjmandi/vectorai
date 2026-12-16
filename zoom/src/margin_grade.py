"""Anonymous article totals and comparisons for a conditional quote-length decision."""

from itertools import combinations

import numpy as np

from .beacon import require
from .margin import MAIN, MODELS, PRICES, decide

WIDTHS = ("64", "96", "128", "full")
POLICIES = (*MODELS, "oracle")
PAIRS = (
    ("field", "constant"),
    ("field", "fraction"),
    ("field", "answer"),
    ("field", "box"),
    ("tree_field", "tree_base"),
    ("tree_field", "tree_answer"),
    ("tree_field", "tree_box"),
    ("field", "tree_field"),
)
DRAWS = 20000


def compress(article, values, groups):
    return {k: np.bincount(article, weights=x, minlength=groups) for k, x in values.items()}


def totals(cuts, labels, models):
    source = labels["source"]
    i = np.flatnonzero(source)
    article = np.unique(labels["article"], return_inverse=True)[1][i]
    groups = int(article.max() + 1)
    target = labels["harm"][i]
    available = ~cuts.same[i]
    n = len(i)
    order = np.arange(n)
    require(
        set(models) == set(MODELS) and (np.bincount(article) > 0).all(),
        "Insufficient calibration data",
    )
    errors = []
    for key in MODELS:
        q = models[key][i]
        error = q - target
        stats = compress(
            article,
            dict(
                count=available.sum(1),
                actual=(target * available).sum(1),
                predicted=(q * available).sum(1),
                loss=(error**2 * available).sum(1),
                absolute=(abs(error) * available).sum(1),
            ),
            groups,
        )
        for g in range(groups):
            errors.append(dict(name=key, group=g, **{k: v[g] for k, v in stats.items()}))
    baseline = labels["grade"][i, -1]
    fees = cuts.paid[i]
    action = []
    for key in (*WIDTHS, *POLICIES):
        fixed = key in WIDTHS
        for price in (-1.0,) if fixed else PRICES:
            if fixed:
                which = np.full(n, WIDTHS.index(key))
            else:
                q = target.copy() if key == "oracle" else models[key][i]
                which = decide(q, price, fees)
            # Charge for the canonical full action even when the same token input has
            # a different score stored under a different batching or device regime.
            which = np.where(
                np.column_stack((cuts.same[i], np.ones(n, bool)))[order, which], 3, which
            )
            grade = labels["grade"][i, which]
            a = np.minimum(2, which)
            reply = (which == 3) | labels["same"][i, a]
            missing = (which != 3) & labels["hidden"][i, a]
            data = dict(
                count=np.ones(n),
                bill=fees[order, which],
                same=reply,
                hidden=missing,
                lost=grade < baseline,
                better=grade > baseline,
                match=grade == baseline,
                harm=np.maximum(0.0, baseline - grade),
                gain=np.maximum(0.0, grade - baseline),
                change=baseline - grade,
                answer=grade,
                original=baseline,
                **{"n" + w: which == k for k, w in enumerate(WIDTHS)},
            )
            stats = compress(article, data, groups)
            for g in range(groups):
                action.append(
                    dict(name=key, price=price, group=g, **{k: v[g] for k, v in stats.items()})
                )
    return errors, action


def lower(work, loss, cap):
    """Minimum conditional loss over fixed mixtures fitting each work limit."""
    w = np.asarray(work, float)
    y = np.asarray(loss, float)
    t = np.asarray(cap, float)
    require(
        w.shape == y.shape == (*t.shape, 4)
        and np.isfinite(w).all()
        and np.isfinite(y).all()
        and np.isfinite(t).all()
        and (np.diff(w, axis=-1) >= 0.0).all()
        and np.all(w[..., 0] <= t),
        "Infeasible budget",
    )
    best = np.min(np.where(w <= t[..., None], y, np.inf), axis=-1)
    for i, j in combinations(range(4), 2):
        ok = (w[..., i] < t) & (w[..., j] > t)
        d = w[..., j] - w[..., i]
        z = (t - w[..., i]) / np.where(ok, d, 1.0)
        candidate = y[..., i] + (y[..., j] - y[..., i]) * z
        best = np.where(ok, np.minimum(best, candidate), best)
    return best


def groups(rows, key):
    result = {}
    for row in rows:
        k = key(row)
        values = result.setdefault(k, {})
        g = int(row["group"])
        require(g not in values, "Repeated group")
        values[g] = row
    n = len(next(iter(result.values())))
    require(n > 0 and all(set(v) == set(range(n)) for v in result.values()), "Incomplete articles")
    return n, {
        k: {
            z: np.array([a[j][z] for j in range(n)], float)
            for z in a[0]
            if z not in {"group", "name", "price"}
        }
        for k, a in result.items()
    }


def interval(boot):
    q = np.quantile(boot[1:], [0.025, 0.975])
    return dict(delta=boot[0], low=q[0], high=q[1])


def grade(errors, action, draws=DRAWS):
    n, cal = groups(errors, lambda z: z["name"])
    n2, paid = groups(action, lambda z: (z["name"], float(z["price"])))
    require(
        n == n2
        and set(cal) == set(MODELS)
        and set(paid) == {(k, -1.0) for k in WIDTHS} | {(k, p) for k in POLICIES for p in PRICES},
        "Incomplete decision set",
    )
    rng = np.random.default_rng(952193)
    weights = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), draws)])
    risks = []
    contrasts = []
    losses = {}
    for name in MODELS:
        a = cal[name]
        count = a["count"].sum()
        base = cal[MODELS[0]]
        require(
            count > 0
            and np.array_equal(a["count"], base["count"])
            and np.array_equal(a["actual"], base["actual"])
            and np.all((weights @ a["count"]) > 0)
            and all(
                np.isfinite(v).all() and (v >= 0.0).all() and (v <= a["count"] + 1.0e-8).all()
                for v in a.values()
            ),
            "Inconsistent forecast totals",
        )
        avg = {k: v.sum() / count for k, v in a.items() if k != "count"}
        risks.append(dict(name=name, count=int(count), **avg))
        losses[name] = (weights @ a["loss"]) / (weights @ a["count"])
    for k, j in PAIRS:
        contrasts.append(
            dict(name=k, reference=j, measure="mse", **interval(losses[k] - losses[j]))
        )
    fixed = [paid[k, -1.0] for k in WIDTHS]
    count = fixed[0]["count"]
    total = count.sum()
    cost = np.stack([f["bill"] for f in fixed], axis=1)
    fbank = {mode: np.stack([f[mode] for f in fixed], axis=1) for mode in ("harm", "change")}
    costboot = weights @ cost
    bank = {k: weights @ y for k, y in fbank.items()}
    bills = weights @ count
    prices = []
    for (name, price), a in paid.items():
        require(
            np.array_equal(a["count"], count)
            and np.allclose(a["lost"] + a["better"] + a["match"], count)
            and np.allclose(sum(a["n" + w] for w in WIDTHS), count)
            and np.allclose(a["harm"] - a["gain"], a["change"])
            and np.allclose(a["original"] - a["answer"], a["change"])
            and np.array_equal(a["original"], fixed[0]["original"])
            and np.all((count > 0) & (count == np.floor(count)))
            and np.all(
                (a["bill"] == np.floor(a["bill"]))
                & (a["bill"] >= 5 * count)
                & (a["bill"] <= 384 * count)
            )
            and all(
                np.all((v >= 0) & (v <= count + 1e-8))
                for k, v in a.items()
                if k not in ("change", "bill")
            )
            and np.all(a["bill"] >= cost[:, 0])
            and np.all(a["bill"] <= cost[:, -1]),
            "Inconsistent outcomes",
        )
        rec = {
            k: (
                int(v.sum())
                if k
                in (
                    "count",
                    "n64",
                    "n96",
                    "n128",
                    "nfull",
                    "same",
                    "hidden",
                    "lost",
                    "better",
                    "match",
                )
                else v.sum() / total
            )
            for k, v in a.items()
        }
        for k, y in fbank.items():
            mix = lower(cost.sum(0), y.sum(0), a["bill"].sum()) / total
            rec["fixed_" + k] = float(mix)
            rec["improvement_" + k] = float(mix) - rec[k]
            if price == MAIN:
                benefit = (lower(costboot, bank[k], weights @ a["bill"]) - weights @ a[k]) / bills
                require(np.isclose(benefit[0], rec["improvement_" + k]), "Unmatched comparison")
                contrasts.append(
                    dict(name=name, reference="fixed", measure=k + "_saved", **interval(benefit))
                )
        prices.append(dict(name=name, price=price, **rec))
    return risks, prices, contrasts
