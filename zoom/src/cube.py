"""What a reader's response to a set of passages allows us to promise.

Small finite tables. The order tests use exact values if supplied as Fractions.
"""

from dataclasses import dataclass
from fractions import Fraction
from itertools import permutations
from math import comb, isfinite


def size(x):
    n = len(x)
    if n < 2 or n & (n - 1) or not all(isfinite(a) for a in x):
        raise ValueError("Expected finite scores at all vertices of a nonempty cube")
    return n.bit_length() - 1


def bits(mask):
    if not isinstance(mask, int) or mask < 0:
        raise ValueError("Check subset")
    while mask:
        lo = mask & -mask
        yield lo
        mask ^= lo


def parents(s):
    return [s ^ b for b in bits(s)]


def path(order):
    result = [0]
    for b in order:
        if b <= 0 or b & (b - 1) or result[-1] & b:
            raise ValueError("Every release must add a different bit")
        result.append(result[-1] | b)
    return tuple(result)


def predecessors(end):
    return (path(p) for p in permutations(bits(end)))


def peak(v, p):
    highest, worst = v[p[0]], 0
    for s in p[1:]:
        highest = max(highest, v[s])
        worst = max(worst, highest - v[s])
    return worst


def envelope(v):
    """Smallest uniform monotone error on the entire cube and attaining pair."""
    size(v)
    arg = list(range(len(v)))
    for s in range(1, len(v)):
        arg[s] = max((s, *(arg[t] for t in parents(s))), key=v.__getitem__)
    pair = max(((arg[s], s) for s in range(len(v))), key=lambda z: v[z[0]] - v[z[1]])
    x, y = pair
    delta = (v[x] - v[y]) / 2
    g = tuple(min(1, max(0, v[u] - delta)) for u in arg)
    if max(v) > 1 or min(v) < 0:
        raise ValueError("Expected a score in the unit interval")
    return delta, pair, g


def retrace(back):
    seq = [len(back) - 1]
    while seq[-1]:
        k = back[seq[-1]]
        if k not in parents(seq[-1]):
            raise ValueError("Invalid predecessor")
        seq.append(k)
    return tuple(reversed(seq))


def try_drop(v, d, strict=False):
    """An attainable peak per vertex. None marks unreachable vertices."""
    if d < 0:
        raise ValueError("Drop cannot be negative")
    h = [None] * len(v)
    h[0] = v[0]
    back = [-1] * len(v)
    for s in range(1, len(v)):
        candidates = [i for i in parents(s) if h[i] is not None]
        if candidates:
            k = min(candidates, key=h.__getitem__)
            gap = h[k] - v[s]
            if gap < d or (gap == d and not strict):
                back[s] = k
                h[s] = max(h[k], v[s])
    if strict and not d:
        return None, (None,) * len(v)
    return (retrace(back) if h[-1] is not None else None), tuple(h)


def min_drop(v):
    """Bisect the set of attainable drops, then check strict infeasibility."""
    size(v)
    choices = {0}
    for t in range(1, len(v)):
        s = t
        while s:
            s = (s - 1) & t
            if v[s] > v[t]:
                choices.add(v[s] - v[t])
    grid = sorted(choices)
    lo, hi = -1, len(grid) - 1
    while lo + 1 < hi:
        k = (lo + hi) // 2
        if try_drop(v, grid[k])[0] is not None:
            hi = k
        else:
            lo = k
    d = grid[hi]
    order, _ = try_drop(v, d)
    bad, witness = try_drop(v, d, True)
    if order is None or peak(v, order) != d or bad is not None:
        raise ArithmeticError("Inconsistent peak proof")
    return d, order, witness


def levels(v):
    m = size(v)
    return tuple(max(v[s] for s in range(len(v)) if s.bit_count() == k) for k in range(m + 1))


@dataclass(frozen=True)
class Regret:
    value: object
    path: tuple
    reachable: frozenset
    sum_value: object
    sum_path: tuple


def regret(v):
    best = levels(v)
    loss = [best[i.bit_count()] - d for i, d in enumerate(v)]
    optima = []
    for join in (max, lambda a, b: a + b):
        score = [0]
        back = [-1]
        for s in range(1, len(v)):
            b = min(parents(s), key=score.__getitem__)
            back.append(b)
            score.append(join(score[b], loss[s]))
        optima.append((score[-1], retrace(back)))
    (d, p), (total, ps) = optima
    reach = set()
    for s, r in enumerate(loss):
        if r < d and (s == 0 or any(t in reach for t in parents(s))):
            reach.add(s)
    result = Regret(d, p, frozenset(reach), total, ps)
    check_cut(v, result)
    return result


def check_cut(v, certificate):
    """Verify a minimax path from its value and cut, without rerunning the DP."""
    best = levels(v)
    d, p, reach = certificate.value, certificate.path, certificate.reachable
    end = len(v) - 1
    if len(p) != len(best) or p[0] != 0 or p[-1] != end or not 0 <= d <= 1:
        raise ValueError("Invalid endpoints or threshold")
    for a, b in zip(p, p[1:], strict=False):
        if a not in parents(b):
            raise ValueError("Skipped a level")
    if max(best[i] - v[s] for i, s in enumerate(p)) != d:
        raise ValueError("Wrong path cost")
    if d == 0:
        return
    if 0 not in reach or end in reach or min(reach) < 0 or max(reach) > end:
        raise ValueError("Invalid source side")
    for s in reach:
        for b in bits(s ^ end):
            t = s | b
            if t not in reach and best[t.bit_count()] - v[t] < d:
                raise ValueError("Invalid cut boundary")


def spectrum(v):
    """Real coefficients in the +/- basis. Preserve rationals when possible."""
    m = size(v)
    u = list(v)
    for i in range(m):
        b = 1 << i
        for s in range(len(u)):
            if not s & b:
                a, c = u[s], u[s | b]
                u[s], u[s | b] = a + c, c - a
    return tuple(x * Fraction(1, len(v)) for x in u)


def grid(a, order):
    """Values of the degree-limited projection on every vertex."""
    m = size(a)
    if not 0 <= order <= m:
        raise ValueError("Invalid order")
    v = [x if s.bit_count() <= order else 0 for s, x in enumerate(a)]
    for i in range(m):
        b = 1 << i
        for s in range(len(v)):
            if not s & b:
                x, y = v[s], v[s | b]
                v[s], v[s | b] = x - y, x + y
    return tuple(v)


def response(a, p):
    m = size(a)
    if len(p) != m or not all(0 <= t <= 1 for t in p):
        raise ValueError("Check passage exposures")
    x = [2 * t - 1 for t in p]
    prod = [1]
    for s in range(1, len(a)):
        b = s & -s
        prod.append(prod[s ^ b] * x[b.bit_length() - 1])
    d = tuple(
        2 * sum(a[s] * prod[s ^ (1 << i)] for s in range(len(a)) if s >> i & 1) for i in range(m)
    )
    return sum(c * u for c, u in zip(a, prod, strict=True)), d


def price(a):
    m = size(a)
    return tuple(
        sum(
            x * Fraction(2, s.bit_count())
            for s, x in enumerate(a)
            if s >> i & 1 and s.bit_count() & 1
        )
        for i in range(m)
    )


def direct(v):
    m = size(v)
    return tuple(
        sum(
            (v[s | (1 << i)] - x) * Fraction(1, m * comb(m - 1, s.bit_count()))
            for s, x in enumerate(v)
            if not s >> i & 1
        )
        for i in range(m)
    )
