"""Address selection from one measured distribution of possible phrases."""

from collections import defaultdict
from time import perf_counter as clock

import numpy as np

from .bind import Line, build, check, earned, merged, verify
from .bind_cap import Layout
from .guten import WIDTHS
from .guten_windows import solve

FEES = (0, 4, 16)
CONTROL = "one"
MAIN = "price"
POLICIES = (CONTROL, MAIN, "address", "forward", "backward", "independent", "mass", "density")
BUDGETS = tuple(map(int, WIDTHS))


def lost(a, b):
    # Both lists are sorted, disjoint and use the same word addresses.
    count = 0
    j = 0
    for u, v in a:
        while j < len(b) and b[j][1] <= u:
            j += 1
        k = j
        count += v - u
        while k < len(b) and b[k][0] < v:
            count -= min(v, b[k][1]) - max(u, b[k][0])
            k += 1
    return count


def ranking(a, w, h, kind):
    check(kind in ("mass", "density"))
    weights = defaultdict(int)
    for (x, y), value in zip(a.tolist(), w.tolist(), strict=True):
        weights[x, y + h] += value
    # Compare ratios exactly with an integer floor and a common upper bound on denominators.
    scale = max(y - x for x, y in weights) ** 2 + 1 if kind == "density" else 1

    def key(term):
        x, y = term
        d = y - x if kind == "density" else 1
        return -(weights[term] * scale // d), x, y

    return sorted(weights, key=key)


def prefix(line, s, w, kind):
    order = ranking(s, w, line.fee, kind)
    row = []
    out = []
    for budget in BUDGETS:
        left = budget - sum(b - a for a, b in row)
        for t in order:
            if not left:
                break
            candidate = merged([*row, t])
            used = sum(b - a for a, b in candidate)
            if used <= budget:
                row = candidate
                left = budget - used
        out.append(line.read(row))
    return out


def evaluate(n, s, w, h, *, inspect=False):
    stages = {}
    t = clock()
    line = Line.make([n], h)
    field = build(line, s, w)
    grid = Layout.from_field(field, s, w)
    stages["compile"] = clock() - t
    t = clock()
    audit = verify(field, s, w)
    second = build(line, s, w, True)
    check(np.array_equal(field.prices, second.prices))
    stages["check"] = clock() - t
    answers = {}
    references = {}
    t = clock()
    size = np.array(BUDGETS) - h
    result = solve(s, w, n, size)
    answers[CONTROL] = [
        [(x, x + y)] for x, y in zip(result.start[0].tolist(), size.tolist(), strict=True)
    ]
    references[CONTROL] = result.gain[0]
    stages[CONTROL] = clock() - t
    t = clock()
    chosen, price = zip(*(field.reveal(b) for b in BUDGETS), strict=True)
    answers["address"] = list(chosen)
    bound = np.array([v.numerator // v.denominator for v in price], "i8")
    stages["address"] = clock() - t
    checked = {}
    for k in ("price", "forward", "backward", "independent"):
        t = clock()
        v = grid.sequence(BUDGETS, k)
        answers[k] = [grid.decode(x) for x in v.take]
        stages[k] = clock() - t
        references[k] = v.gain
        check(all(line.price(c) == b for c, b in zip(answers[k], v.spent, strict=True)))
        if k == "independent":
            check((v.gain <= bound).all())
            checked.update(states=v.states, diagonals=v.diagonals, entries=v.visits)
            if inspect:
                u = grid.solve(BUDGETS, direct=True)
                for key in ("take", "spent", "gain"):
                    check(np.array_equal(getattr(v, key), getattr(u, key)))
        if k == "price":
            checked.update(reduced=v.states, used=v.visits)
    for k in ("mass", "density"):
        t = clock()
        answers[k] = prefix(line, s, w, k)
        stages[k] = clock() - t
    check(set(answers) == set(POLICIES))
    scores = []
    views = []
    for k in POLICIES:
        rows = answers[k]
        gains = np.array([earned(row, s, w) for row in rows], "i8")
        check((np.diff(gains) >= 0).all() and (gains <= references["independent"]).all())
        if k in references:
            check(np.array_equal(gains, references[k]))
        for i, row in enumerate(rows):
            check(row == merged(row) and all(0 <= a < b <= n for a, b in row))
            check(line.price(row) <= BUDGETS[i])
            if i and k != "independent":
                check(lost(rows[i - 1], row) == 0)
        scores.append(gains)
        views.extend(rows)
    info = dict(
        cells=len(field.prices),
        groups=audit[0],
        parts=audit[1],
        tallest=field.stats.depth,
        splits=field.stats.splits,
        upper=field.stats.limit,
        checks=field.stats.tests,
        **checked,
    )
    return views, np.stack(scores), bound, info, stages
