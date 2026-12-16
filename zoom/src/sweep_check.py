"""Verify mixtures and the global lower bound with arbitrary-precision integers.

No optimizer, native pricing extension, corpus or learned parameters are required.
"""

from fractions import Fraction
from math import lcm

from .beacon import require
from .channel import unpack_policy
from .menu_bound import Problem, check
from .sweep import GATE, MODES, PROFILES, UNIT, F


def prefix_min(width, groups, updates):
    """Minimum over all fees after each complete group. No group can be split.

    The native proposer keeps suffixes of a difference array. Here leaves
    store the actual cost of each fee and nodes track lazy prefix additions.
    Padded leaves are identical to the last actual fee throughout the scan.
    """
    require(type(width) is int and width > 0, "Invalid number of thresholds")
    size = 1 << (width - 1).bit_length()
    best = [0] * (2 * size)
    lazy = [0] * size
    minimum = 0
    entered = 0
    for priority, rows in enumerate(groups, 1):
        for i in rows:
            for stop, value in updates[i]:
                if stop == width:
                    best[1] += value
                    if size > 1:
                        lazy[1] += value
                    continue
                x = size + stop
                while x > 1:
                    if x & 1:
                        best[x - 1] += value
                        if x < size:
                            lazy[x - 1] += value
                    x >>= 1
                    h = x * 2
                    left, right = best[h], best[h + 1]
                    best[x] = lazy[x] + (left if left < right else right)
        if best[1] < minimum:
            minimum = best[1]
            entered = priority
    return minimum, entered


def scaled(prices):
    require(
        len(prices) == 4 and all(isinstance(p, Fraction) and p >= 0 for p in prices),
        "Wrong price vector",
    )
    denom = lcm(*(p.denominator for p in prices))
    return denom, [int(p * denom) for p in prices]


def increments(profile, mode, unit, mu):
    """At each depth relax the terminal rule only as specified by the chosen class."""
    values = profile.grade.tolist()
    masks = profile.eligible(mode).tolist()
    updates = []
    base = 0
    a, b, c, d = mu
    for grades, choices, ends in zip(values, masks, profile.cut.tolist(), strict=True):
        pay = [a * r + b * s + c * u + d * v for r, s, u, v in grades]
        current = -pay[0]
        base += current
        row = []
        for k, bits in enumerate(choices, 1):
            end = ends[k - 1]
            if not end:
                break
            if k < 8 and ends[k] == end:
                continue
            best = pay[(bits & -bits).bit_length() - 1]
            bits &= bits - 1
            while bits:
                q = pay[(bits & -bits).bit_length() - 1]
                if q > best:
                    best = q
                bits &= bits - 1
            value = k * unit - best
            if value != current:
                row.append((end, value - current))
            current = value
        updates.append(row)
    return base, updates


def all_gates(profile, mode, denom, prices):
    unit = F * denom
    base, updates = increments(profile, mode, unit, prices)
    for gates in profile.start.T:
        parts = [[] for _ in range(int(gates.max()) + 1)]
        for row, rank in enumerate(gates.tolist()):
            parts[rank].append(row)
        value, opening = prefix_min(profile.width, parts, updates)
        yield base + value, opening


def primal(tables, counts, record):
    mode = record["mode"]
    require(mode in MODES and set(record) == {"mode", "actions", "weights", "prices"}, "Bad proof")
    mix, prices = unpack_policy(record)
    n = counts[0]
    columns = []
    tags = []
    for a in record["actions"]:
        if a is None:
            row = [8 * n * UNIT, 0, 0, 0, 0]
            key = dict(clock="reference", u=0, v=0, gate="all", opening=0, fee=0)
        else:
            require(
                set(a) == {"profile", "gate", "opening", "fee", "terminal"}
                and type(a["profile"]) is int
                and 0 <= a["profile"] < len(tables),
                "Unidentified order",
            )
            index = a["profile"]
            row = tables[index].column(mode, a["gate"], a["opening"], a["fee"], a["terminal"])
            c, u, v = PROFILES[index]
            key = dict(clock=c, u=u, v=v, gate=GATE[a["gate"]], opening=a["opening"], fee=a["fee"])
        columns.append(row)
        tags.append(key)
    require(len(mix) == 1 and set(mix[0]) == set(range(len(columns))), "Wrong support")
    problem = Problem([columns], tuple(v * F for v in counts))
    witness = check(problem, mix, prices)
    names = ("f1", "source", "late", "hard")
    rows = []
    for j, w in sorted(mix[0].items()):
        cost, *loss = columns[j]
        rows.append(
            dict(
                mode=mode,
                **tags[j],
                share=float(w),
                reads=cost / (UNIT * n),
                **{k: -x / (UNIT * size) for k, x, size in zip(names, loss, counts, strict=True)},
            )
        )
    return witness, prices, rows


def verify(tables, counts, record):
    witness, prices, rows = primal(tables, counts, record)
    denom, p = scaled(prices)
    n = counts[0]
    mode = record["mode"]
    raw = 8 * n * F * denom
    prices_paid = sum(x * weight for x, weight in zip(counts, p, strict=True)) * F
    proposals = []
    for (c, u, v), table in zip(PROFILES, tables, strict=True):
        for gate, (best, opening) in zip(GATE, all_gates(table, mode, denom, p), strict=True):
            raw = min(raw, best)
            local = Fraction(100 * best - prices_paid, denom * n * UNIT)
            proposals.append(
                dict(
                    mode=mode,
                    clock=c,
                    u=u,
                    v=v,
                    gate=gate,
                    opening=opening,
                    lower=float(local),
                    numerator=local.numerator,
                    denominator=local.denominator,
                )
            )
    lower = Fraction(100 * raw - prices_paid, denom * UNIT * n)
    upper = witness.high / (UNIT * n)
    require(0 <= lower <= witness.low / (UNIT * n) <= upper, "Invalid certificate")
    names = ("f1", "source", "late", "hard")
    verdict = dict(
        mode=mode,
        n=n,
        active=witness.active,
        exact=int(lower == upper),
        lower=float(lower),
        upper=float(upper),
        gap=float(upper - lower),
        above_one=int(lower > 1),
        within_one=int(upper <= 1),
        low_num=lower.numerator,
        low_den=lower.denominator,
        high_num=upper.numerator,
        high_den=upper.denominator,
        **{"price_" + k: float(q) for k, q in zip(names, prices, strict=True)},
        **{
            k: float(-x / (UNIT * y)) for k, x, y in zip(names, witness.losses, counts, strict=True)
        },
    )
    return verdict, rows, proposals
