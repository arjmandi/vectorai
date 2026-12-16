"""Exact one-parameter stopping envelope and independently checkable supporting lines."""

from dataclasses import dataclass

from .ceiling import (
    ONE,
    ZERO,
    Costs,
    Q,
    bits,
    certify,
    check,
    excess,
    expectation,
    rational,
    root,
    subset_sums,
)


@dataclass(frozen=True)
class Line:
    origin: Q
    mask: int
    slope: Q
    value: Q

    def __call__(self, t):
        return self.value + (t - self.origin) * self.slope


def intersect(a, b):
    if a.slope == b.slope:
        raise ValueError("Parallel supports")
    return (a(ZERO) - b(ZERO)) / (b.slope - a.slope)


@dataclass(frozen=True)
class Result:
    x: Q
    y: Q
    supports: tuple[Line, ...]
    calls: int


def minimize(lo, hi, oracle):
    """Use one active supporting affine function per point. Closed interval."""
    calls = 0

    def at(t):
        nonlocal calls
        calls += 1
        check(lo <= t <= hi, "Outside constraint")
        s = oracle(t)
        check(s.origin == t, "Wrong point")
        return s

    a = at(lo)
    if a.slope >= 0 or lo == hi:
        return Result(lo, a.value, (a,), calls)
    b = at(hi)
    if b.slope <= 0:
        return Result(hi, b.value, (b,), calls)
    while True:
        t = intersect(a, b)
        check(a.origin <= t <= b.origin, "Invalid bracket")
        c = at(t)
        check(c.value >= a(t) == b(t), "Nonconvex witness")
        if c.value == a(t):
            return Result(t, c.value, (a, b), calls)
        if c.slope == 0:
            return Result(t, c.value, (c,), calls)
        if c.slope < 0:
            check(c.slope > a.slope, "No progress to right")
            a = c
        else:
            check(c.slope < b.slope, "No progress to left")
            b = c


def bisect(lo, hi, oracle, depth, scale=ONE):
    check(type(depth) is int and depth >= 0 and lo <= hi and scale > 0, "Invalid bracket")
    for _ in range(depth):
        t = (lo + hi) / 2
        q = oracle(t)
        if q.slope == 0:
            return q.value, q.value
        if q.slope < 0:
            lo = t
        else:
            hi = t
    m = oracle((lo + hi) / 2)
    return m.value - scale * (hi - lo) / 2, m.value


def clipped(law, a, charge):
    """Smallest expected maximum against every deterministic rival."""
    check(0 <= a <= excess(law, ZERO) and charge >= 0, "Impossible fallback or cost")
    high = root(law, min(charge, excess(law, a)))
    upper = tuple((p, min(y, high)) for p, y in law)
    need = a - excess(upper, ZERO)
    low = ZERO
    if need > 0:
        # Invert E[(s-min(Y,high))_+] by reflecting around the cap.
        reflected = tuple((p, high - y) for p, y in upper)
        low = high - root(reflected, need)
    values = tuple((p, max(low, y)) for p, y in upper)
    check(
        low <= a <= high
        and excess(values, ZERO) >= a
        and sum(p * max(ZERO, y - w) for (p, y), (_, w) in zip(law, values, strict=True)) <= charge,
        "Incorrect limits",
    )
    return values


class Test:
    __test__ = False

    def __init__(self, sites, price, b=ZERO, z=ONE, flat=False):
        self.case = case = Costs.initial(sites, price, b, z)
        self.b = rational(b)
        self.a = tuple(rational(t.prior * t.before) for t in sites)
        self.j = None if b == case.floor else self.a.index(case.floor)
        self.hi = rational(case.floor)
        self.lo = (
            self.hi
            if self.j is None
            else max([self.b] + [v for k, v in enumerate(self.a) if k != self.j])
        )
        self.mass = case.price * case.z
        self.unit = subset_sums(case.fees)
        self.flat = flat
        if flat:
            floor = case.z - sum(case.drops)
            self.f = subset_sums(
                [case.price * c * (floor + d) for c, d in zip(case.fees, case.drops, strict=True)]
            )
        else:
            self.f = case.prices()
        self.pair = [self.mass * u - k for u, k in zip(self.unit, self.f, strict=True)]
        check(min(self.pair) >= 0, "Negative interaction")

    def charges(self, t):
        check(self.lo <= t <= self.hi, "Not a separator")
        return tuple(
            excess(law, t) + (t - self.hi if i == self.j else ZERO)
            for i, law in enumerate(self.case.laws)
        )

    def support(self, t, mask):
        check(0 < mask <= self.case.all, "Invalid witness")
        # No optimization needed to check this supporting line.
        terms = list(bits(mask))
        slope = ZERO
        value = self.pair[mask]
        for j in terms:
            for p, y in self.case.laws[j]:
                if y > t:
                    slope -= p
                    value += p * (y - t)
            if j == self.j:
                value += t - self.hi
                slope += ONE
        return Line(t, mask, Q(slope, self.unit[mask]), Q(value, self.unit[mask]))

    def oracle(self, t):
        a = subset_sums(self.charges(t))
        j = max(range(1, len(a)), key=lambda i: Q(a[i] + self.pair[i], self.unit[i]))
        return self.support(t, j)

    def verify(self, record):
        check(
            len(record.supports) in (1, 2) and self.lo <= record.x <= self.hi, "Wrong certificate"
        )
        axes = [self.lo, self.hi]
        for line in record.supports:
            check(
                self.lo <= line.origin <= self.hi and self.support(line.origin, line.mask) == line,
                "Bad support",
            )
        if len(record.supports) == 2:
            axes.append(min(self.hi, max(self.lo, intersect(*record.supports))))
        lower = min(max(line(t) for line in record.supports) for t in axes)
        check(lower == record.y == self.oracle(record.x).value, "Invalid minimum")
        return record

    def solve(self):
        return self.verify(minimize(self.lo, self.hi, self.oracle))

    def joint(self, x):
        check(
            len(x) == len(self.case.laws)
            and min(x) >= 0
            and all(v <= w for v, w in zip(subset_sums(x), self.f, strict=True)),
            "Infeasible independent charges",
        )
        laws = [clipped(law, a, v) for law, a, v in zip(self.case.laws, self.a, x, strict=True)]
        return expectation(laws, self.b)

    def apply(self, record):
        charges = self.charges(record.x)
        totals = subset_sums(charges)
        scale = min([ONE] + [Q(f, v) for f, v in zip(self.f, totals, strict=True) if v > 0])
        value = self.joint(tuple(x * scale for x in charges))
        added = max(t - f for t, f in zip(totals, self.f, strict=True))
        check(
            (added == 0) == (record.y <= self.mass) == (scale == 1) == (value == self.hi),
            "Certificate discrepancy",
        )
        return dict(
            separator=value, scale=scale, path=self.hi + added, certified=record.y <= self.mass
        )

    def previous(self):
        check(not self.flat, "No earlier flat certificate")
        return self.joint(certify(self.case).prices)

    def free(self):
        return expectation(self.case.laws, self.b)
