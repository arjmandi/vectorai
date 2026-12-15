"""Independent check of a paid set with integer enclosures and exact comparisons.

The checker consumes numerical arrays only. No fitted models or evaluation
labels are required. The C++17 extension uses unsigned 128-bit intermediates.
"""

import sys
from dataclasses import dataclass
from functools import cmp_to_key
from time import perf_counter as clock

import numpy as np

from .native import extension

BITS = 55
UNIT = 1 << BITS


def vector(values, slack):
    """Floor exact normalized binary rationals. A designated entry takes the remainder."""
    terms = []
    for val in values:
        num, den = float(val).as_integer_ratio()
        if num < 0:
            raise ValueError("Negative probability")
        terms.append((num, den))
    denom = max(d for n, d in terms)
    nums = [n * (denom // d) for n, d in terms]
    total = sum(nums)
    if not total:
        raise ValueError("Empty probability law")
    result = [(n << BITS) // total for n in nums]
    result[slack] += UNIT - sum(result)
    return result


def weights(discounts):
    out = []
    prev = UNIT
    for d in discounts:
        num, den = float(d).as_integer_ratio()
        x = (num << BITS) // den
        if not (0 <= x <= prev and num <= den):
            raise ValueError("Discount outside [0,1] or out of order")
        out.append(x)
        prev = x
    return np.array(out, dtype=np.uint64)


def convert(p, a, b, disc):
    if (
        p.ndim != 2
        or p.shape[0] < 1
        or not 1 <= p.shape[1] - 1 <= 32
        or a.ndim != 1
        or b.shape != a.shape
        or not 1 <= len(a) <= 32
        or disc.ndim != 1
        or not 1 <= len(disc) <= 32
        or any(x.dtype != np.float64 or not np.isfinite(x).all() for x in (p, a, b, disc))
        or np.any(np.diff(disc) > 0)
    ):
        raise ValueError("Check binary probability arrays and discounts")
    on = np.array(vector(b, int(b.argmax())), dtype=np.uint64)
    off = np.array(vector(a, int(a.argmax())), dtype=np.uint64)
    if np.min(off) == 0:
        raise ValueError("Reference support too small on this grid")
    priors = np.array([vector(row, -1)[:-1] for row in p], dtype=np.uint64)
    return priors, off, on, weights(disc)


def radius(m, bins, k):
    perturb = 2 * (m * bins + 1 + min(k, m))
    discount = m * (m + 3) + 2 * m + 2
    heights = m * (bins + 1)
    return perturb + 2 * discount + 2 * heights


@dataclass
class Enclosure:
    lower: np.ndarray
    upper: np.ndarray
    units: int
    prepare: float
    numeric: float


def enclose(p, a, b, d):
    engine = extension("harmonic_integer")
    if engine.bits != BITS:
        raise ValueError("Fixed-point scale mismatch")
    start = clock()
    data = convert(p, a, b, d)
    mid = clock()
    v = engine.prices(*data)
    margin = radius(v.shape[1], len(a), len(d))
    lo = np.maximum(0, v - margin)
    hi = np.minimum(UNIT, v + margin)
    if np.max(lo - hi) > 0:
        raise ArithmeticError("Invalid computed enclosure")
    return Enclosure(lo, hi, margin, mid - start, clock() - mid)


def ordered(values, cost):
    """Descending priorities for unscaled integer values and square-root fees."""
    if len(values) != len(cost):
        raise ValueError("Mismatched fees and values")
    numerators = [int(i) ** 2 for i in values]
    denominators = [int(c) for c in cost]
    if min(denominators) <= 0 or min(values) < 0:
        raise ValueError("Negative score or nonpositive cost")

    def compare(i, j):
        return numerators[j] * denominators[i] - numerators[i] * denominators[j]

    # Stable ties preserve input (question, candidate) order.
    return sorted(range(len(values)), key=cmp_to_key(compare))


def sufficient(lower, upper, prices, cap, paid):
    if not (
        lower.shape == upper.shape == prices.shape == paid.shape
        and paid.dtype == bool
        and prices.dtype.kind in "iu"
        and lower.dtype.kind in "iu"
        and upper.dtype.kind in "iu"
        and np.all(lower >= 0)
        and np.all(upper >= lower)
    ):
        raise ValueError("Invalid interval, fee or membership")
    fee = list(map(int, prices.ravel()))
    used = paid.ravel().tolist()
    if sum(c for c, v in zip(fee, used, strict=True) if v) > cap:
        return False, None
    worst = np.where(paid, lower, upper).ravel()
    forced = 0
    slack = None
    for i in ordered(worst, fee):
        if used[i]:
            forced += fee[i]
        else:
            diff = forced + fee[i] - cap
            if slack is None or diff < slack:
                slack = diff
    return slack is None or slack > 0, slack


def verify(p, a, b, d, fee, paid, sizes):
    if (
        sizes.ndim != 1
        or sizes.dtype.kind not in "iu"
        or not len(sizes)
        or min(sizes) < 1
        or sum(map(int, sizes)) != len(p)
        or p.shape != (len(fee), 33)
        or fee.shape != paid.shape
        or fee.shape[1] != 32
        or fee.dtype.kind not in "iu"
        or paid.dtype != bool
        or fee.min() <= 0
    ):
        raise ValueError("Invalid proof input")
    box = enclose(p, a, b, d)
    rows = []
    start = 0
    t = clock()
    for community, n in enumerate(sizes):
        end = start + int(n)
        for group, idx in enumerate(range(start, end, 50)):
            s = slice(idx, min(end, idx + 50))
            cap = sum(map(int, fee[s, :16].ravel())) // 2
            ok, gap = sufficient(box.lower[s], box.upper[s], fee[s], cap, paid[s])
            rows.append(
                dict(
                    community=community,
                    group=group,
                    start=idx,
                    n=s.stop - idx,
                    budget=cap,
                    selected=int(paid[s].sum()),
                    spent=sum(map(int, fee[s][paid[s]])),
                    certified=int(ok),
                    forced_slack=gap,
                )
            )
        start = end
    stats = dict(
        questions=len(p),
        blocks=len(rows),
        certified=sum(x["certified"] for x in rows),
        covered=sum(x["n"] * x["certified"] for x in rows),
        prices=fee.size,
        purchases=int(paid.sum()),
        bits=BITS,
        units=box.units,
        normalize_s=box.prepare,
        solver_s=box.numeric,
        decision_s=clock() - t,
    )
    return stats, rows


def replay(path):
    with np.load(path, allow_pickle=False) as f:
        return verify(**dict(f))


def main():
    stats, _ = replay(sys.argv[1])
    print(stats)
    if stats["certified"] != stats["blocks"]:
        raise SystemExit("Some blocks are not certified")


if __name__ == "__main__":
    main()
