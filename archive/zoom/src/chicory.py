"""Reference-only constraints on exact list answers. No disambiguation using another label."""

import numpy as np

from .caraway_scope import Scope
from .ginkgo import price
from .guten import WIDTHS, check
from .lupine_answer import ARMS, TAGS, decode
from .lupine_model import Batch
from .mulberry_grade import address

TOL = 1e-8
POLICY = (
    "actual",
    "count_winner",
    "count_bound",
    "exterior",
    "starts",
    "ends",
    "exterior_starts",
    "exterior_ends",
    "all",
)
METRICS = ("listed", "component", "one_component", "count_tie")
SCALE = ("all", *map(str, WIDTHS))


def legal_matrix(costs, mask, score):
    offsets = np.r_[0, np.cumsum(costs)]
    distance = offsets[1:][None, :] - offsets[:-1, None]
    legal = (distance >= 1) & (distance <= 30) & mask[:, 0, None] & mask[None, :, 1]
    return np.where(legal, score[:, 0, None] + score[None, :, 1], -np.inf)


def exterior(matrix, k):
    n = len(matrix)
    z = matrix[0].copy()
    for _ in range(k - 1):
        possible = np.empty(n)
        possible[0] = -np.inf
        possible[1:] = np.maximum.accumulate(z[:-1])
        z = (matrix + possible[:, None]).max(axis=0)
    return z[-1]


def constraints(a, raw, target):
    # Positive-word coordinates and inclusive end words.
    v = a.convert(target)
    start, end = v.T
    left, right = int(start[0]), int(end[-1]) + 1
    goal = raw[start, 0].sum() + raw[end, 1].sum()
    w = a.witnesses
    seen = (w[:, 0] <= left) & (w[:, 1] >= right)
    check(seen.any())
    lo = w[seen, 0].min()
    hi = w[seen, 1].max()
    matrix = legal_matrix(a.costs[left:right], a.mask[left:right], raw[left:right])
    top = exterior(matrix, len(v))
    prefix = np.r_[0, np.cumsum(a.costs)]
    u = raw[start, 0].sum()
    both_start = u
    for i, (begin, r) in enumerate(zip(start, [*start[1:], hi], strict=True)):
        good = a.mask[begin:r, 1] & ((prefix[begin + 1 : r + 1] - prefix[begin]) <= 30)
        value = raw[begin:r, 1][good].max()
        u += value
        both_start += value if i < len(start) - 1 else raw[end[-1], 1]
    q = raw[end, 1].sum()
    both_end = q
    for i, (begin, r) in enumerate(zip([lo, *(end[:-1] + 1)], end, strict=True)):
        good = a.mask[begin : r + 1, 0] & ((prefix[r + 1] - prefix[begin : r + 1]) <= 30)
        value = raw[begin : r + 1, 0][good].max()
        q += value
        both_end += value if i else raw[start[0], 0]
    z = np.array([top, u, q, both_start, both_end, goal])
    check(np.all(np.isfinite(z)) and (z >= goal - TOL).all())
    check(both_start <= min(top, u) + TOL and both_end <= min(top, q) + TOL)
    return z


def bounds(page, bits, s, truth, coefs, read, i):
    guard = Scope.make(bits, "wide")
    options = []
    supports = []
    for key in truth.text:
        v = address(page.ids, key)
        if v:
            options.append(v)
        if v and len(v) <= 6 and page.witness(v, 30):
            supports.append((v, np.r_[True, np.asarray(WIDTHS) >= price(v, guard)]))
    minimum = min((len(t) for t, _ in supports), default=0)
    batch = Batch.make([s])
    total = np.zeros((len(ARMS), len(POLICY), len(SCALE)), bool)
    stats = np.zeros((len(ARMS), len(METRICS)), bool)
    earlier = decode(page.ids, *[read[k][i] for k in ("word", "source", "sizes")])
    for j, key in enumerate(ARMS):
        raw, bias = batch.raw(coefs[key])
        # Counterfactual enumeration by size uses the same endpoint scores.
        z = batch.area.solve(raw, bias, decode=True)
        idx = TAGS.index(key + "_mode")
        k = int(np.argmax(z.best[0, 1:])) + 1 if key != "single" else 1
        if not np.isfinite(z.best[0, k]):
            check(not supports and not earlier[idx][0])
            continue
        winner = z.choice(s.layout, 0, 0, k)
        check(winner == earlier[idx][0])
        solo = z.choice(s.layout, 0, 0, 1)
        stats[j, :3] = [
            len(winner) > 1,
            any(set(winner) & set(u) for u in options),
            any(solo[0] in u for u in options),
        ]
        for unit, price_mask in supports:
            probe = constraints(s.layout, raw, unit)
            h = len(unit)
            mode = z.choice(s.layout, 0, 0, h)
            count = z.best[0, h] - bias[0, h]
            check(count >= probe.max() - TOL)
            match = mode == unit
            hits = np.r_[winner == unit, match, count <= probe[-1] + TOL, probe <= probe[-1] + TOL]
            check((hits[:3] <= hits[1:4]).all() and (hits[2] <= hits[3:]).all())
            total[j] |= hits[:, None] & price_mask[None, :]
            stats[j, 3] |= bool(hits[2] and not match)
    return minimum, total, stats
