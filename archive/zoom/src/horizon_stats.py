"""Integer support points and paired, article-level uncertainty for the five comparisons."""

from collections import Counter
from dataclasses import dataclass

import numpy as np

DRAWS = 20_000
SEED = 840529
LEVELS = (0.95, 0.99)


def hull(points):
    """Triples of total multiply-adds, total successes and name."""
    table = {}
    for c, s, name in points:
        if not (
            isinstance(c, (int, np.integer))
            and isinstance(s, (int, np.integer))
            and c > 0
            and s >= 0
            and name
        ):
            raise ValueError("Check fixed comparator")
        c, s = int(c), int(s)
        if c not in table or s > table[c][0] or (s == table[c][0] and name < table[c][1]):
            table[c] = (s, name)
    if not table:
        raise ValueError("Empty frontier")
    result = []
    for c in sorted(table):
        s, name = table[c]
        if result and s <= result[-1][1]:
            continue
        while len(result) >= 2:
            a, b = result[-2:]
            if (b[1] - a[1]) * (c - b[0]) > (s - b[1]) * (b[0] - a[0]):
                break
            result.pop()
        result.append((c, s, name))
    return result


@dataclass(frozen=True)
class Match:
    left: str
    right: str
    weight: float
    cost: int
    success: float


def buy(envelope, budget):
    if not envelope or budget < envelope[0][0]:
        raise ValueError("No fixed policy at that work")
    low = envelope[0]
    for high in envelope[1:]:
        if budget < high[0]:
            if budget == low[0]:
                break
            p = (budget - low[0]) / (high[0] - low[0])
            return Match(low[2], high[2], p, int(budget), float(low[1] + (high[1] - low[1]) * p))
        low = high
    return Match(low[2], low[2], 0.0, low[0], float(low[1]))


def draw(count, replicates=DRAWS, seed=SEED):
    if min(count, replicates) < 1:
        raise ValueError("No whole groups")
    picks = np.random.default_rng(seed).integers(count, size=(replicates, count))
    draws = np.zeros((replicates + 1, count), np.int64)
    draws[0] = 1
    np.add.at(draws, (np.arange(1, replicates + 1)[:, None], picks), 1)
    return draws


def interval(name, unit, values):
    x = np.asarray(values, float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Incomplete paired sample")
    result = dict(contrast=name, unit=unit, estimate=float(x[0]), draws=len(x) - 1)
    for level in LEVELS:
        v = (1.0 - level) * 0.5
        a, b = np.quantile(x[1:], [v, 1.0 - v], method="linear")
        s = str(round(100 * level))
        result["lo" + s] = float(a)
        result["hi" + s] = float(b)
    return result


def group(items, methods, books):
    v = {}
    for row in items:
        key = row["name"], row["article"]
        if key in v:
            raise ValueError("Duplicate observation")
        v[key] = row
    if len(v) != books * len(methods):
        raise ValueError("Missing or extraneous observations")
    return {m: [v[m, i] for i in range(books)] for m in methods}


def samples(weights, sequence, key, dtype=np.int64):
    x = np.asarray([r[key] for r in sequence], dtype)
    if weights.shape[1] != len(x) or not np.isfinite(x).all():
        raise ValueError("Mismatched paired data")
    return weights @ x


def mixed(weights, scheduled, adaptive, total):
    names = sorted(scheduled)
    ops = np.array([[r["ops"] for r in scheduled[k]] for k in names], np.int64)
    success = np.array([[r["same"] for r in scheduled[k]] for k in names], np.int64)
    charges = (weights @ ops.T).tolist()
    counts = (weights @ success.T).tolist()
    target = samples(weights, adaptive, "mac")
    actual = samples(weights, adaptive, "same")
    used = Counter()
    out = []
    for i, c in enumerate(target):
        h = hull(zip(charges[i], counts[i], names, strict=True))
        pick = buy(h, int(c))
        if i:
            used[pick.left, pick.right] += 1
        else:
            observed = pick
        out.append(100 * (int(actual[i]) - pick.success) / int(total[i]))
    changes = [
        dict(
            left=a,
            right=b,
            draws=n,
            observed=int((a, b) == (observed.left, observed.right)),
            weight=observed.weight if (a, b) == (observed.left, observed.right) else "",
        )
        for (a, b), n in sorted(used.items())
    ]
    if (observed.left, observed.right) not in used:
        changes.append(
            dict(
                left=observed.left,
                right=observed.right,
                draws=0,
                observed=1,
                weight=observed.weight,
            )
        )
    return interval("adaptive_minus_static", "agreement_points", out), changes


def primary(items, fixed, books, replicates=DRAWS):
    weights = draw(books, replicates)
    data = group(items, sorted({v["name"] for v in items}), books)
    static = group(fixed, sorted({v["name"] for v in fixed}), books)
    native = data["native"]
    for row in [*data.values(), *static.values()]:
        if [x["n"] for x in row] != [x["n"] for x in native]:
            raise ArithmeticError("Incompatible request sets")
    total = samples(weights, native, "n")
    hard = samples(weights, native, "hard_n")
    if min(total) <= 0 or min(hard) <= 0:
        raise ValueError("An empty resampling group requires review")

    def totalprice(rows):
        return samples(weights, rows, "bill", float) + samples(weights, rows, "serve", float)

    def gain(left, right, field):
        dtype = float if field == "kl" else np.int64
        return samples(weights, data[left], field, dtype) - samples(
            weights, data[right], field, dtype
        )

    price = totalprice(native)
    result = [
        interval("wide_minus_low", "accuracy_points", 100 * gain("wide", "low", "correct") / total),
        interval("tangent_minus_relative", "nats", gain("tangent", "relative", "kl") / total),
        interval("one_step_minus_reference", "nats", gain("share_1_1", "published", "kl") / total),
        interval("native_over_once", "total_ratio", price / totalprice(data["once"])),
    ]
    curve, changes = mixed(weights, static, data["v_change"], total)
    result.append(curve)
    detail = []
    for name in sorted(data):
        for what, unit, values in (
            ("accuracy", "points", 100 * gain(name, "native", "correct") / total),
            ("hard", "points", 100 * gain(name, "native", "hard_correct") / hard),
            ("agreement", "points", 100 * gain(name, "native", "same") / total),
            ("cost", "native_over_method", price / totalprice(data[name])),
        ):
            detail.append(dict(name=name, **interval(what, unit, values)))
    return result, changes, detail
