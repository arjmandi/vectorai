"""Article sums, resampling, common choices of depth and calibration diagnostics."""

from collections import defaultdict

import numpy as np

from .beacon import agreement, locate, require, strength
from .beacon_field import SIZE
from .menu_bound import SCALE, amount

DRAWS = 10000
SEED = 271643
METRICS = (
    "reads",
    "tokens",
    "equal",
    "contains",
    "f1",
    "source",
    "late",
    "hard",
    "f1_delta",
    "source_delta",
    "late_delta",
    "hard_delta",
)
QUALITY = ("f1_delta", "source_delta", "late_delta", "hard_delta")


def column_totals(ledger, masks):
    """Integer totals for the fixed-mixture lower bound, including signed binary64 grades."""
    require(np.unique(SIZE[masks]).size == 1, "Count must be constant")
    z = ledger.choose(masks)
    i = np.arange(ledger.n)
    f = [
        amount(float(a)) - amount(float(b))
        for a, b in zip(ledger.f1[:, -1], ledger.f1[i, masks], strict=True)
    ]
    return [
        int(SIZE[masks[0]]) * ledger.n * SCALE,
        sum(f),
        -int(z["source_delta"].sum()) * SCALE,
        *(sum(v for v, keep in zip(f, ledger.flags[:, j], strict=True) if keep) for j in (2, 3)),
    ]


def totals(ledger, result):
    groups, ids = np.unique(ledger.article, return_inverse=True)
    use = ledger.flags
    answer = []
    for j in range(len(groups)):
        sel = ids == j
        row = dict(
            article=j,
            n=int(sel.sum()),
            n_late=int(use[sel, 2].sum()),
            n_hard=int(use[sel, 3].sum()),
        )
        for key in METRICS:
            sub = key.split("_")[0]
            who = sel
            value = key
            if sub in ("late", "hard"):
                who = sel & use[:, 2 if sub == "late" else 3]
                value = "f1_delta" if key.endswith("_delta") else "f1"
            row[key] = float(result[value][who].sum())
        answer.append(row)
    return answer


def draws(group_counts, n=DRAWS, seed=SEED):
    r = np.random.default_rng(seed)
    answer = []
    for m in group_counts:
        require(type(m) is int and m > 0, "Empty stratum")
        index = r.integers(0, m, size=(n, m))
        counts = np.zeros((n, m))
        np.add.at(counts, (np.arange(n)[:, None], index), 1)
        answer.append(counts)
    return np.vstack((np.ones((1, sum(group_counts))), np.column_stack(answer)))


def transforms(rows, weights, keys=METRICS):
    use = ("n", "n_late", "n_hard", *keys)
    data = np.array([[r[k] for k in use] for r in rows], float)
    raw = weights @ data
    require(raw[:, :3].min() > 0, "A resample lost a protected group")
    return {
        k: raw[:, j + 3] / raw[:, 1 if k.startswith("late") else 2 if k.startswith("hard") else 0]
        for j, k in enumerate(keys)
    }


def interval(values):
    require(np.isfinite(values).all() and len(values) >= 2, "Invalid uncertainty input")
    v = np.quantile(values[1:], [0.01, 0.025, 0.975, 0.99])
    return dict(estimate=values[0], lo=v[1], hi=v[2], lo99=v[0], hi99=v[3])


def envelope(values, budget):
    """Optimal fixed F1 under mean read allowance, with new endpoints in every resample."""
    n = len(budget)
    require(
        values.shape == (n, 9)
        and np.isfinite(values).all()
        and np.isfinite(budget).all()
        and min(budget) >= 0
        and max(budget) <= 8,
        "Unmatched fixed depth",
    )
    best = values[:, 0].copy()
    a = np.zeros(n, dtype=int)
    b = a.copy()
    fraction = np.zeros(n)
    for left in range(9):
        for right in range(left, 9):
            level = (
                np.zeros(n) if right == left else np.clip((budget - left) / (right - left), 0, 1)
            )
            objective = values[:, left] + level * (values[:, right] - values[:, left])
            better = (budget >= left) & (objective > best)
            best[better] = objective[better]
            a[better] = left
            b[better] = right
            fraction[better] = level[better]
    return best, a, b, fraction


def benchmark(entries, queue, replicates=DRAWS):
    """Bootstrap decisions as actually taken. Static competitors can be reselected per draw."""
    controls = [
        (f"{key}_{k}", key, k) for k in range(9) for key in ("retrieval", "locator", "learned")
    ]
    ref = entries[controls[0][0]]
    count = defaultdict(int)
    for r in ref:
        count[r["panel"]] += 1
    w = draws(list(count.values()), replicates)
    norm = [(r["panel"], r["article"], r["n"], r["n_late"], r["n_hard"]) for r in ref]

    def get(label, keys):
        rows = entries[label]
        require(
            norm == [(r["panel"], r["article"], r["n"], r["n_late"], r["n_hard"]) for r in rows],
            "Lost pairing",
        )
        return transforms(rows, w, keys)

    fixed = np.stack([get(k, ("f1",))["f1"] for k, _, _ in controls], axis=1).reshape(len(w), 9, 3)
    scores = fixed.max(axis=2)
    labels = np.array([v[0] for v in controls]).reshape(9, 3)
    best = labels[np.arange(9), fixed[0].argmax(axis=1)]
    history = []
    front = []
    contrasts = []
    gate = []
    first = get(queue[0], METRICS)
    for j, label in enumerate(queue):
        item = get(label, METRICS) if j else first
        for key, v in item.items():
            history.append(dict(method=label, measure=key, **interval(v)))
            if j:
                contrasts.append(dict(method=label, measure=key, **interval(first[key] - v)))
        top, a, b, p = envelope(scores, item["reads"])
        i, k = (a[0], b[0])
        if p[0] == 1:
            i = k
        if p[0] == 0:
            k = i
        front.append(
            dict(
                method=label,
                reads=item["reads"][0],
                left=best[i],
                right=best[k],
                share=float(p[0]) if i != k else 0.0,
                alternative=top[0],
                **interval(item["f1"] - top),
            )
        )
        certificate = {k: interval(item[k]) for k in (*QUALITY, "reads")}
        ok = all(certificate[k]["estimate"] >= -0.01 for k in QUALITY)
        safe = all(certificate[k]["lo99"] >= -0.01 for k in QUALITY)
        gate.append(
            dict(
                method=label,
                quality=int(ok),
                strong_quality=int(safe),
                reads=certificate["reads"]["estimate"],
                upper=certificate["reads"]["hi99"],
                pass_mean=int(ok and certificate["reads"]["estimate"] <= 1),
                pass_all=int(safe and certificate["reads"]["hi99"] <= 1),
            )
        )
    return history, front, contrasts, gate


def probability_check(y, raw, est, source):
    """Brier is unscaled, summing over all categories for categorical targets."""
    p = est.winner
    i = np.arange(len(p))
    w = strength(y, raw).argmax(1)
    lead = locate(y)
    truth = agreement(y, raw)[:, 0]
    out = []

    def add(key, s, t):
        s, t = np.asarray(s, float), np.asarray(t, float)
        if s.ndim == 1:
            s = np.stack((1 - s, s), axis=1)
            t = np.stack((1 - t, t), axis=1)
        require(
            s.shape == t.shape
            and len(s) > 0
            and np.allclose(t.sum(1), 1)
            and np.allclose(s.sum(1), 1),
            "Wrong target distribution",
        )
        out.append(
            dict(
                target=key,
                n=len(s),
                classes=s.shape[1],
                chosen=float((s.argmax(1) == t.argmax(1)).mean()),
                brier=float(np.square(s - t).sum(1).mean()),
                log_loss=float(-np.log(np.clip(s[t.astype(bool)], 1e-12, 1)).mean()),
                predicted=float(s[:, -1].mean()) if s.shape[1] == 2 else "",
                observed=float(t[:, -1].mean()) if s.shape[1] == 2 else "",
            )
        )

    winners = np.arange(8) == w[:, None]
    for key in ("winner", "source", "raw"):
        add(key + "_against_winner", getattr(est, key), winners)
    select = source.any(1)
    add("source_given_retrieved", est.source[select], source[select])
    add("match_given_win", est.same[w == lead], truth[w == lead])
    add("cheap_match", p[i, lead] * est.same, truth)
    return out
