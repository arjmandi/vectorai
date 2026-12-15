"""Price partial support against the adjacent passage, without touching answer labels."""

from dataclasses import dataclass

import numpy as np

from .last import CUTS, quantile
from .native import extension

INFINITE = 10**9
FIRST = (22, 58, 234)
RISK = (0.025, 0.05, 0.02)
RULES = ("live", "band", "rank")
TWICE = (3, 4, 6)
SCHEDULES = ((0, 8), *((u, r) for u in TWICE for r in range(2, 6)))
COUNTS = (
    "edges",
    "pairs",
    "distinct",
    "union_pairs",
    "union_distinct",
    "initial_pairs",
    "initial_distinct",
    "touched",
    "exact_scores",
    "second",
    "rounds",
)
SLICE = tuple(slice(sum(CUTS[:s]), sum(CUTS[: s + 1])) for s in range(3))


@dataclass(frozen=True)
class Plan:
    rule: str
    u: int
    r: int
    t: int

    def __post_init__(self):
        if (
            self.rule not in RULES
            or (self.u, self.r) not in SCHEDULES
            or not all(isinstance(z, int) for z in (self.u, self.r, self.t))
            or not 0 <= self.t < INFINITE
        ):
            raise ValueError("Check policy")

    @property
    def initial(self):
        return self.r * self.t // 8

    @property
    def key(self):
        return f"{self.rule}_{self.u}_{self.r}_{self.t}"

    def packed(self):
        return RULES.index(self.rule), self.u, self.r, self.t

    def achieved(self, raw):
        if raw.shape[-3:] != (3, 4, 3):
            raise ValueError("Wrong quantile array")
        row = raw[..., RULES.index(self.rule), :, :]
        ok = row[..., 0, :] <= self.t
        if self.u:
            ok &= row[..., TWICE.index(self.u) + 1, :] <= self.initial
        return ok


def prices(raw):
    """Minimum sufficient prices. Infinite if the cheap prefix missed a winner."""
    if raw.shape[-3:] != (3, 4, 3) or raw.dtype.kind != "i" or np.any((raw < 0) | (raw > INFINITE)):
        raise ValueError("Wrong calibration shape")
    x = raw.astype(np.int64)
    need = [x[..., 0, :]]
    for u, r in SCHEDULES[1:]:
        threshold = x[..., TWICE.index(u) + 1, :]
        first = (8 * threshold + r - 1) // r
        need.append(np.minimum(np.maximum(need[0], first), INFINITE))
    return np.stack(need, axis=-2)


def calibrate(raw):
    if raw.ndim != 4 or len(raw) != 749:
        raise ValueError("Check development count")
    request = prices(raw).max(axis=-1)
    rows = []
    for alpha in RISK:
        for i, method in enumerate(RULES):
            for j, (u, r) in enumerate(SCHEDULES):
                need = request[:, i, j]
                t = int(quantile(need, alpha))
                p = Plan(method, u, r, t)
                mask = p.achieved(raw).all(axis=-1)
                if not np.array_equal(mask, need <= t):
                    raise ArithmeticError("Non-invertible price")
                rows.append(
                    dict(
                        alpha=alpha, rule=method, u=u, r=r, t=t, covered=int(mask.sum()), n=len(raw)
                    )
                )
    return rows


def unpack(row):
    return Plan(row["rule"], int(row["u"]), int(row["r"]), int(row["t"]))


def unique(rows):
    return tuple(dict.fromkeys(unpack(row) for row in rows))


def plans(rows):
    expected = [(alpha, method, u, r) for alpha in RISK for method in RULES for u, r in SCHEDULES]
    if [(float(x["alpha"]), x["rule"], int(x["u"]), int(x["r"])) for x in rows] != expected:
        raise ValueError("Wrong price menu")
    return unique(rows)


def choose(rows, stats):
    options = plans(rows)
    if (
        stats.shape != (749, len(options), 3, len(COUNTS))
        or stats.dtype.kind not in "iu"
        or np.any(stats < 0)
    ):
        raise ValueError("Wrong development work")
    total = stats.sum(axis=(0, 2), dtype=np.int64)
    table = []
    selected = []
    for x in rows:
        i = options.index(unpack(x))
        table.append(dict(**x, pairs=int(total[i, 1]), distinct=int(total[i, 2])))

    def cost(row):
        return tuple(int(row[k]) for k in ("pairs", "distinct", "u", "r"))

    for alpha in RISK:
        for method in RULES:
            a = [z for z in table if z["rule"] == method and float(z["alpha"]) == alpha]
            selected.append(dict(version="fitted", **min(a, key=cost)))
            selected.append(dict(version="single", **a[0]))
    selected.extend(dict(version="challenge", **z) for z in table if z["rule"] == "rank")
    return table, selected


def make(record, module="neighbor"):
    r = record.index
    b = r.residual
    return extension(module).Record(
        r.ends.astype("i"),
        r.slots.astype("i"),
        len(r.centers),
        b.packed,
        b.amplitude.astype("f") * np.float32(b.scale),
        b.offsets(slice(None)),
    )


def trace(reader, ids, prepared):
    q = prepared
    return extension("neighbor").Trace(
        reader, ids.astype("i"), q.center, q.slope, q.marker, q.bias, q.table
    )


def ranking(x):
    if x.ndim != 1 or len(x) < max(FIRST) or len(x) > 65535 or not np.isfinite(x).all():
        raise ValueError("Check request")
    return np.argsort(-x, kind="stable").astype("i")


def score(trace, asks):
    return trace.run(np.asarray([p.packed() for p in asks], dtype="i"))


def exact(orders, truth):
    if orders.shape[-1] != sum(CUTS) or truth.shape != (len(orders), max(CUTS)) or orders.ndim != 3:
        raise ValueError("Check answer sizes")
    return np.stack(
        [(orders[..., s] == truth[:, None, :k]).all(-1) for s, k in zip(SLICE, CUTS, strict=True)],
        axis=-1,
    )


def sufficient(raw, asks):
    return np.stack([p.achieved(raw) for p in asks], axis=-2)


def validate(tracework, orders, truth, raw, asks, widths):
    if (
        tracework.shape != (len(orders), len(asks), 3, len(COUNTS))
        or widths.ndim != 2
        or widths.shape[0] != len(orders)
        or widths.shape[1] < max(FIRST)
        or np.any(tracework < 0)
    ):
        raise ValueError("Wrong bill")
    ok = exact(orders, truth)
    enough = sufficient(raw, asks)
    if np.any(enough & ~ok):
        raise ArithmeticError("Failure despite sufficient separation")
    n, pairs, visited, combined, seen, first, opened, pages, same, b, rounds = np.moveaxis(
        tracework, -1, 0
    )
    want = np.cumsum(widths[:, : max(FIRST)], axis=1)[:, np.array(FIRST) - 1]
    expected = np.array(
        [[(p.u * k + 1) // 2 if p.u else m for k, m in zip(CUTS, FIRST, strict=True)] for p in asks]
    )
    steps = np.array([2 if p.u and p.initial < p.t else 1 for p in asks])
    tests = (
        n == want[:, None, :],
        b == expected,
        rounds == steps[:, None],
        opened <= first,
        first <= pairs,
        opened <= visited,
        visited <= pairs,
        pairs <= 32 * visited,
        pages <= FIRST,
        pages <= visited,
        same <= CUTS,
        visited <= seen,
        seen <= n,
        pairs <= combined,
        combined <= 32 * seen,
        seen <= combined,
        combined[:, :, 0] == pairs[:, :, 0],
        seen[:, :, 0] == visited[:, :, 0],
        np.diff(combined, axis=2) >= 0,
        np.diff(seen, axis=2) >= 0,
        combined <= np.cumsum(pairs, axis=2),
        seen <= np.cumsum(visited, axis=2),
    )
    if not all(np.all(q) for q in tests):
        raise ArithmeticError("Impossible partial work")
    return ok, enough
