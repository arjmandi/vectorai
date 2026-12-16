"""A finite service decision with three observable partitions and two clairvoyant controls."""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction

from .menu_bound import SCALE, Problem, check, encode, ratio, require

NAMES = ("only", "fixed1", "fixed2", "fixed4", "fixed8")
COST = (0, 1, 2, 4, 8)
VIEWS = ("none", "rank", "span")
SCOPES = (*VIEWS, "block", "request")
RULES = {"protected": (4, 1), "ordinary": (2, 1), "strict": (4, 0)}
TARGETS = ("f1", "source", "late", "hard")


@dataclass(frozen=True)
class Entry:
    size: int
    rank: int
    width: int
    late: int
    hard: int
    delta: tuple

    def __post_init__(self):
        require(
            all(type(v) is int for v in (self.size, self.rank, self.width, self.late, self.hard)),
            "Use integral counts, flags and sides",
        )
        require(
            self.size > 0
            and 1 <= self.rank <= 8
            and 0 <= self.width <= 3
            and self.late in (0, 1)
            and self.hard in (0, 1),
            "Check the observation",
        )
        require(
            len(self.delta) == len(COST) - 1
            and all(
                type(f) is int and abs(f) <= SCALE and type(h) is int and h in (-SCALE, 0, SCALE)
                for f, h in self.delta
            ),
            "Check signed errors",
        )

    def signal(self, view):
        if view == "none":
            return 0
        if view == "rank":
            return self.rank - 1
        if view == "span":
            return (self.rank - 1) * 4 + self.width
        if view == "request":
            return self.rows()
        raise ValueError("Unknown observation")

    def rows(self):
        return tuple(
            (w * SCALE, f, h, self.late * f, self.hard * f)
            for w, (f, h) in zip(COST, (*self.delta, (0, 0)), strict=True)
        )

    def json(self):
        return [
            self.size,
            self.rank,
            self.width,
            self.late,
            self.hard,
            *[list(t) for t in self.delta],
        ]

    @classmethod
    def from_json(cls, row):
        return cls(*row[:5], tuple(tuple(t) for t in row[5:]))


def zero():
    return [[0] * 5 for _ in COST]


def accumulate(into, increment, weight):
    for dst, source in zip(into, increment, strict=True):
        for j, x in enumerate(source):
            dst[j] += weight * x


def grouped(cases, view):
    groups = defaultdict(zero)
    for t in cases:
        accumulate(groups[t.signal(view)], t.rows(), t.size)
    return [groups[g] for g in sorted(groups)]


def coefficients(cases, view):
    """Combine interchangeable events within a signal. Retain the exact counts."""
    if view not in VIEWS:
        raise ValueError("Need a defined free observation")
    ret = defaultdict(int)
    for row in cases:
        values = row.rows()
        ret[(row.signal(view), values)] += row.size
    return [(g, ret[(g, rows)], rows) for g, rows in sorted(ret)]


def verify(cases, blocks):
    require(bool(cases) and bool(blocks), "Missing data")
    n = sum(v.size for v in cases)
    late = sum(v.size * v.late for v in cases)
    hard = sum(v.size * v.hard for v in cases)
    all_rows = grouped(cases, "none")[0]
    subtotal = zero()
    for b in blocks:
        require(
            len(b) == 5 and all(len(r) == 5 and all(type(x) is int for x in r) for r in b),
            "Check block format",
        )
        m, r = divmod(b[1][0], SCALE)
        require(0 < m <= 128 and r == 0, "Check block size")
        require(
            [v[0] for v in b] == [m * w * SCALE for w in COST] and all(x == 0 for x in b[-1][1:]),
            "Wrong pass prices or reference",
        )
        require(all(abs(x) <= m * SCALE for v in b for x in v[1:]), "Impossible total loss")
        accumulate(subtotal, b, 1)
    require(subtotal == all_rows, "Grouped and request totals disagree")
    return n, n, late, hard


def task(cases, blocks, denom, view, rule):
    number, epsilon = RULES[rule]
    groups = blocks if view == "block" else grouped(cases, view)
    budget = tuple(d * epsilon * SCALE // 100 for d in denom[:number])
    return Problem([[tuple(row[: number + 1]) for row in group] for group in groups], budget)


def pack_policy(weights, prices):
    return dict(
        weights=[[[i, encode(x)] for i, x in sorted(v.items())] for v in weights],
        prices=[encode(x) for x in prices],
    )


def unpack_policy(record):
    weights = []
    for group in record["weights"]:
        pay = {a: ratio(v) for a, v in group}
        require(len(pay) == len(group), "Repeated mixture component")
        weights.append(pay)
    return weights, [ratio(x) for x in record["prices"]]


def evaluate(cases, blocks, denom, record):
    view, rule = record["view"], record["rule"]
    p = task(cases, blocks, denom, view, rule)
    weights, prices = unpack_policy(record)
    proof = check(p, weights, prices)
    full = blocks if view == "block" else grouped(cases, view)
    counts = [Fraction(0)] * len(COST)
    losses = [Fraction(0)] * 4
    for b, w in zip(full, weights, strict=True):
        n = b[1][0] // SCALE
        for a, v in w.items():
            counts[a] += v * n
            for j, diff in enumerate(b[a][1:]):
                losses[j] += diff * v
    require(
        sum(counts) == denom[0]
        and sum(n * c * SCALE for n, c in zip(counts, COST, strict=True)) == proof.high,
        "Prices or shares disagree",
    )
    require(tuple(losses[: len(prices)]) == proof.losses, "Wrong outcome")
    unit = denom[0] * SCALE
    low = proof.low / unit
    high = proof.high / unit
    return dict(
        view=view,
        rule=rule,
        n=denom[0],
        groups=len(p.blocks),
        randomized=sum(len(b) > 1 for b in weights),
        exact=int(proof.exact),
        low=float(low),
        high=float(high),
        gap=float(high - low),
        **{k: float(v / denom[0]) for k, v in zip(NAMES, counts, strict=True)},
        **{k: float(-s / (SCALE * d)) for k, s, d in zip(TARGETS, losses, denom, strict=True)},
        **{
            "price_" + k: float(prices[i]) if i < len(prices) else "" for i, k in enumerate(TARGETS)
        },
    ), (low, high)


def verify_file(data):
    require(
        data["version"] == 1 and data["unit"] == SCALE and data["actions"] == list(NAMES),
        "Wrong routing experiment",
    )
    events = [Entry.from_json(v) for v in data["histogram"]]
    groups = data["blocks"]
    counts = verify(events, groups)
    require(tuple(data["denom"]) == counts, "Changed denominators")
    rows = []
    tests = {}
    for record in data["tests"]:
        key = (record["view"], record["rule"])
        require(key not in tests, "Repeated result")
        r, tests[key] = evaluate(events, groups, counts, record)
        rows.append(r)
    require(set(tests) == {(s, k) for s in SCOPES for k in RULES}, "Incomplete grid")
    for rule in RULES:
        for x, y in (
            ("none", "rank"),
            ("rank", "span"),
            ("span", "request"),
            ("none", "block"),
            ("block", "request"),
        ):
            require(tests[x, rule][1] >= tests[y, rule][0], "Disordered information")
    for view in SCOPES:
        require(
            tests[view, "ordinary"][0] <= tests[view, "protected"][1]
            and tests[view, "protected"][0] <= tests[view, "strict"][1],
            "Disordered quality",
        )
    return rows, tests
