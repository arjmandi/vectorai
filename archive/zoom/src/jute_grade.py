"""Reference-only comparisons at all offsets. The sealed choices are never changed."""

import numpy as np

from .caraway_scope import Scope
from .chicory import exterior, legal_matrix
from .ginkgo import price
from .guten import WIDTHS, check
from .jute import NEG, UNIT, K, Sweep, select
from .jute_candidates import cell
from .mulberry_grade import address
from .oregano import CAP
from .oregano_field import Law

KEYS = (
    "literal",
    "required_list",
    "screen48",
    "screen112",
    "screen224",
    "single_right",
    "list_right",
    "proposed_multiple",
    "saved",
    "changed_count",
)
ORACLES = ("window", "exterior", "supported")
DIAGNOSTIC = ("original", "deployed", "global", "personal", "any_count")


def gold(page, bits, annotations):
    """Use complete literal annotation sets. Never mix component addresses across voters."""
    guard = Scope.make(bits, "wide")
    out = {}
    for y in annotations:
        if len(y) > K:
            continue
        v = address(page.ids, y)
        if v and page.witness(v, CAP):
            out[v] = price(v, guard)
    return out


def bounds(law, i, pairs):
    """The first start and last end are fixed. Every interior boundary uses its own role."""
    k = len(pairs)
    check(k and k <= K and law.limit == CAP)
    left, right = law.ptr[i : i + 2]
    u = law.position[left:right]
    if not len(u) or u[0] > pairs[0][0] or u[-1] < pairs[-1][1] - 1:
        return None
    target = np.asarray(pairs, dtype=int) - [0, 1]
    sub = np.searchsorted(u, target) + left
    check(np.array_equal(law.position[sub], target))
    _, total, _ = law.score(i, sub)
    lo, hi = sub[0, 0], sub[-1, 1] + 1
    matrix = legal_matrix(law.words[lo:hi], law.mask[lo:hi], law.scores[lo:hi, 2:])
    # Two terms of the interior-only matrix are fixed on every path.
    adjust = (
        law.scores[lo, 0]
        - law.scores[lo, 2]
        + law.scores[hi - 1, 1]
        - law.scores[hi - 1, 3]
        + law.bias[i, k]
    )
    best = exterior(matrix, k) + adjust
    check(total <= best)
    return total, best


def flags(cost):
    return np.r_[True, np.asarray(WIDTHS) >= cost]


def ceilings(page, record, goals):
    result = np.zeros((len(ORACLES), 4), bool)
    if not goals:
        return result
    law = Law.from_reader(page, record)
    d = law.solve()
    for unit, cost in goals.items():
        feasible = flags(cost)
        result[-1] |= feasible
        count = len(unit)
        seen = False
        for i in range(len(law.bias)):
            v = bounds(law, i, unit)
            if v is None:
                continue
            seen = True
            actual, top = v
            check(actual <= top <= d.best[i, count])
            if cell(law, i, count, d) == unit:
                check(actual == top == d.best[i, count])
                result[0] |= feasible
            if actual == top:
                result[1] |= feasible
        check(seen)
    check(np.all(result[1:] >= result[:-1]))
    return result


def outcomes(z, i, j, goals, multi):
    y = np.zeros((K, len(KEYS) - 2), bool)
    for k in range(K):
        if z["scores"][i, j, k] == NEG:
            continue
        unit = tuple(map(tuple, z["words"][i, j, k, : k + 1]))
        y[k, 7] = k > 0
        if unit not in goals:
            continue
        check(goals[unit] == z["costs"][i, j, k])
        y[k, [0, 2, 3, 4]] = flags(goals[unit])
        y[k, 1] = multi
        y[k, 5] = k == 0
        y[k, 6] = k > 0
    return y


def one(scores, key, kind, y, shift=None):
    s = Sweep.make(scores, key, kind)
    labels = s.active(0)
    old = (y & labels[:, :, None]).any(1)
    saved = old[:, 0, None] & y[:, :, 0]
    values = np.concatenate((y, saved[:, :, None], ~labels[:, :, None]), axis=2)
    x = s.candidates()
    v = s.totals(x, values)
    a = select(v, x)
    chosen = int(x[a] if shift is None else shift)
    results = []
    for b in (0, chosen, int(x[a])):
        take = s.active(b)
        s.choice(b)
        results.append((values & take[:, :, None]).any(1))
    original, new, ideal = results
    check(np.array_equal(original[:, :-2], old))
    check(np.array_equal(ideal.sum(0), v[a]))
    check(np.array_equal(new[:, -2], original[:, 0] & new[:, 0]))
    check(ideal[:, 0].sum() >= max(new[:, 0].sum(), original[:, 0].sum()))
    effect = (y & s.ok[:, :, None]).any(1)
    count = y.any(1)
    ix = [0, 2, 3, 4]
    best = np.stack([*(z[:, ix] for z in results), effect[:, ix], count[:, ix]], axis=1)
    check((best[:, 3:4] >= best[:, :3]).all() and (best[:, 4] >= best[:, 3]).all())
    q = dict(
        offset=chosen,
        shift=chosen / UNIT,
        levels=len(x),
        ideal=int(x[a]),
        global_shift=int(x[a]) / UNIT,
    )
    for k, t in enumerate(KEYS):
        for name, value in zip(DIAGNOSTIC[:3], results, strict=True):
            q[name + "_" + t] = int(value[:, k].sum())
    for name in ("single", "list"):
        idx = KEYS.index(name + "_right")
        q["lost_" + name] = int((original[:, idx] & ~new[:, idx]).sum())
        q["added_" + name] = int((new[:, idx] & ~original[:, idx]).sum())
    return q, best, new[:, :5]
