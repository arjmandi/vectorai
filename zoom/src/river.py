"""A common option price for two nested top lists. No retrieval labels are inputs."""

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

M = 512
SIZES = (3, 8)
BANDS = (1, 3, 8, 16, 32, 64, 128, 256, M)
BAND = np.repeat(np.arange(len(BANDS)), np.diff((0, *BANDS)))
FEES = (0.00025, 0.001, 0.004, 0.016, 0.064)
UNIT = 1.0 / math.sqrt(2.0 * math.pi)
PREFIX = (0, 4, 8, 16, 32, 64, 128, M)
CAP = 128
OFFSET = 0.005


def heat(gap, width):
    """Excess over the current hinge. Width is the standard deviation."""
    d, s = np.broadcast_arrays(np.abs(np.asarray(gap, float)), np.asarray(width, float))
    if not np.isfinite(d).all() or not np.isfinite(s).all() or np.any(s < 0):
        raise ValueError("Invalid normal parameters")
    with np.errstate(over="ignore"):
        z = d / np.where(s > 0, s, 1)
        return np.maximum(0, s * UNIT * np.exp(-0.5 * z**2) - d * ndtr(-z))


def quadrature(gap, width, n):
    if not all(map(math.isfinite, (gap, width))) or width < 0 or type(n) is not int or n < 1:
        raise ValueError("Invalid observation or grid")
    if width == 0:
        return 0.0, 0.0
    t = width * (np.arange(1, n + 1) / n)
    with np.errstate(over="ignore", divide="ignore"):
        f = UNIT * np.exp(-0.5 * (gap / t) ** 2)
    inner = math.fsum(f[:-1])
    return (inner + UNIT * (gap == 0)) * (width / n), (inner + f[-1]) * (width / n)


def display(v, sizes=SIZES):
    score = np.sort(np.asarray(v))[::-1]
    if score.ndim != 1 or not sizes or any(not 1 <= k < len(score) for k in sizes):
        raise ValueError("Invalid display")
    return sum(score[:k].mean() for k in sizes)


def support(means, ids, sizes):
    if (
        means.ndim != 1
        or means.dtype != np.float64
        or not np.isfinite(means).all()
        or ids.shape != means.shape
        or ids.dtype.kind not in "ui"
        or not sizes
        or any(type(k) is not int or not 1 <= k < len(ids) for k in sizes)
    ):
        raise ValueError("Invalid boundary or scores")
    order = np.lexsort((ids, -means))
    seq = means[order]
    k = np.asarray(sizes)
    mid = 0.5 * seq[k - 1] + 0.5 * seq[k]
    return order, seq, mid


def prices(means, ids, scales, sizes=SIZES):
    """Single exact inspection, supporting upper and cheap absolute margin, by score order."""
    order, seq, mid = support(means, ids, sizes)
    k = np.asarray(sizes)
    if scales.shape != seq.shape:
        raise ValueError("One width for each rank")
    cut = np.where(np.arange(len(seq)) < k[:, None], seq[k, None], seq[k - 1, None])
    shared = mid[:, None] - seq
    direct = heat(cut - seq, scales)
    bound = heat(shared, scales)
    return order, {
        "one": np.sum(direct / k[:, None], axis=0),
        "dual": np.sum(bound / k[:, None], axis=0),
        "gap": -np.min(np.abs(shared), axis=0),
    }


@dataclass(frozen=True)
class Plan:
    rule: str
    depth: int = 0
    width: str = "band"
    unit: str = "row"
    fee: float = 0.0

    def __post_init__(self):
        if self.rule == "lead":
            if self.depth not in PREFIX or self.width != "band":
                raise ValueError("Ineligible leading count")
        elif self.rule in ("kg", "gap"):
            if self.depth not in PREFIX[1:-1] or self.width != "band":
                raise ValueError("Ineligible marginal count")
        elif self.rule in ("one", "dual"):
            if (
                self.depth != 0
                or self.width not in ("band", "flat")
                or self.unit not in ("row", "token")
                or self.fee not in FEES
            ):
                raise ValueError("Invalid price or width")
            return
        else:
            raise ValueError("Unknown observation rule")
        if self.unit != "row" or self.fee != 0.0:
            raise ValueError("Fixed plan has a variable charge")

    @property
    def name(self):
        if self.rule in ("one", "dual"):
            return f"{self.rule}_{self.width}_{self.unit}_{self.fee:g}"
        return f"{self.rule}_{self.depth}"


LEAD = tuple(Plan("lead", k) for k in PREFIX)
ANCHOR = Plan("lead", 32)
STATIC, LOCAL = LEAD[0], LEAD[-1]
FIXED = LEAD + tuple(Plan(mode, d) for mode in ("kg", "gap") for d in PREFIX[1:-1])
VARIABLE = tuple(
    Plan(mode, width=w, unit=u, fee=f)
    for mode in ("one", "dual")
    for w in ("band", "flat")
    for u in ("row", "token")
    for f in FEES
)
PLANS = {p.name: p for p in (*FIXED, *VARIABLE)}


def calibration(residuals):
    if (
        residuals.ndim != 2
        or residuals.shape[1] != M
        or len(residuals) == 0
        or not np.isfinite(residuals).all()
    ):
        raise ValueError("Check sorted residuals")
    rows = []
    for group in range(-1, len(BANDS)):
        mask = np.ones(M, bool) if group == -1 else BAND == group
        r = residuals[:, mask].astype(float)
        rms = float(np.sqrt(np.mean(r * r)))
        rows.append(
            dict(
                group=group,
                n=r.size,
                mean=r.mean(),
                absolute=np.abs(r).mean(),
                rms=rms,
                sigma=max(0.05, rms),
            )
        )
    return rows


def scales(rows):
    if [int(r["group"]) for r in rows] != list(range(-1, len(BANDS))):
        raise ValueError("Check scale order")
    s = np.array([r["sigma"] for r in rows], float)
    if not np.isfinite(s).all() or s.min() < 0.05:
        raise ValueError("Invalid estimated width")
    return {"band": s[BAND + 1], "flat": np.full(M, s[0])}


def choose(table):
    if set(table) != set(PLANS):
        raise ValueError("Check development menu")
    base = table[LOCAL.name]
    answers = []
    for kind in ("one", "dual"):
        available = [p for p in VARIABLE if p.rule == kind]
        for target in ("cheap", "best"):

            def order(p, target=target):
                row = table[p.name]
                loss = max(base[k] - row[k] for k in ("hit", "complete"))
                return (
                    max(OFFSET, loss) if target == "cheap" else loss,
                    row["positions"],
                    row["depth"],
                    p.name,
                )

            plan = min(available, key=order)
            loss, count, depth, name = order(plan)
            answers.append(
                dict(family=kind, target=target, name=name, loss=loss, positions=count, depth=depth)
            )
    return answers


def indices_for(p, order, offers, ids, lengths):
    """Indices into the unsorted nominee panel."""
    if p.rule == "lead":
        return order[: p.depth]
    gain = offers["one" if p.rule == "kg" else p.rule]
    cost = lengths[order] / 128 if p.unit == "token" else 1.0
    value = gain / cost
    ranked = order[np.lexsort((ids[order], -value))]
    if p.rule in ("gap", "kg"):
        return ranked[: p.depth]
    return ranked[: min(CAP, int(np.sum(value > p.fee)))]


def acquire(p, means, ids, lengths, scale):
    if (
        means.shape != (M,)
        or lengths.shape != means.shape
        or lengths.dtype.kind not in "ui"
        or np.any(lengths < 3)
        or np.any(lengths > 300)
    ):
        raise ValueError("Check masked source lengths")
    if p.rule == "lead":
        order, _, _ = support(means, ids, SIZES)
        return order[: p.depth]
    order, offers = prices(means, ids, scale[p.width])
    return indices_for(p, order, offers, ids, lengths)


def selected(rows):
    if [(r["family"], r["target"]) for r in rows] != [
        (mode, choice) for mode in ("one", "dual") for choice in ("cheap", "best")
    ]:
        raise ValueError("Check selection receipt")
    if any(PLANS[r["name"]].rule != r["family"] for r in rows):
        raise ValueError("Check family labels")
    return tuple(dict.fromkeys(PLANS[r["name"]] for r in rows))
