"""Interval bounds using only the cell marginals. See THEORY §§1049 and 1050."""

import numpy as np

from .guten import check
from .holly import Sheet, corners, legal, menu, signature, verify


def directed(x, y):
    """Match arrivals before or at departures. Break ties in favor of the newest mass."""
    check(x.ndim == 1 and x.shape == y.shape and x.dtype.kind in "iu" and y.dtype.kind in "iu")
    check((x >= 0).all() and (y >= 0).all() and sum(map(int, x)) == sum(map(int, y)) < (1 << 58))
    output = []
    arrivals = []
    for j, (win, out) in enumerate(zip(x, y, strict=True)):
        if win:
            arrivals.append([j, int(win)])
        rest = int(out)
        while rest:
            check(bool(arrivals))
            i, left = arrivals[-1]
            take = min(rest, left)
            output.append((i, j, take))
            rest -= take
            if take == left:
                arrivals.pop()
            else:
                arrivals[-1][1] -= take
    check(not arrivals)
    check(len(output) <= max(0, np.count_nonzero(x) + np.count_nonzero(y) - 1))
    return output


def upper_law(p, step, width):
    """One sparse maximizer for every possible display, under a size condition."""
    verify(p, width)
    n = len(p)
    check(step >= 1 and min(n, step) <= width)
    z = np.zeros_like(p, dtype="i8")
    for a in range(0, n, step):
        for b in range(a, n, step):
            block = p[a : a + step, b : b + step]
            if not block.any():
                continue
            x, y = np.zeros((2, n + width), "i8")
            if a == b:
                x[a : a + block.shape[0]] = block.sum(axis=1)
                y[b : b + block.shape[1]] = block.sum(axis=0)
                for i, j, t in directed(x, y):
                    z[i, j] += t
            else:
                x[b : b + block.shape[1]] = block.sum(axis=0)
                y[a + width - 1 : a + width - 1 + block.shape[0]] = block.sum(axis=1)
                for i, j, t in directed(x, y):
                    z[j - width + 1, i] += t
    check(signature(p.astype("i8"), step) == signature(z, step))
    verify(z, width)
    return z


def sharp(sheet, width, left, right):
    """Read only boundary entries. In an overlong diagonal cell use two relaxations."""
    check(width > 0)
    A, C, G, B = corners(sheet.n, sheet.step, left, right)
    h = sheet.edge
    low, old = sheet.bounds(left, right)
    if low == old:
        return low, old
    total = h(A, B) - h(C, B) - h(A, G) + h(C, G)
    known = h(C, right) + h(left, G) - h(C, G)

    def start(k):
        x = min(C, max(A, k))
        return h(A, B) - h(x, B) - h(A, G) + h(x, G)

    def end(k):
        x = min(B, max(G, k))
        return h(A, x) - h(C, x) - h(A, G) + h(C, G)

    base = end(right) - start(left)
    check(known + max(0, base) == low and 0 <= total)
    high = old
    if A == G:
        high = min(high, known + base + min(start(k) - end(k) for k in range(left, right + 1)))
    if A != G or C - A > width:
        t = right - width + 1
        limit = base if t > left else min(end(k + width - 1) - start(k) for k in range(t, left + 1))
        high = min(high, known + limit)
    check(low <= high <= old)
    return low, high


def census(n, width, weight, steps=(8, 4, 2, 1)):
    """Find both extrema by enumeration and test whether a common assignment exists."""
    check(1 <= n <= 6 and 1 <= width <= n and 0 <= weight <= 6)
    runs, on = menu(n)
    distributions = list(legal(n, width, weight))
    incidence = np.array(
        [[[int(a <= s <= e < b) for e in range(n)] for s in range(n)] for a, b in runs], "i8"
    )

    def options(p):
        return on @ (incidence.reshape(len(runs), -1) @ p.ravel())

    actual = np.array([options(p) for p in distributions])
    prev = np.full_like(actual, weight)
    results = []
    for step in steps:
        groups = {}
        for i, p in enumerate(distributions):
            groups.setdefault(signature(p, step), []).append(i)
        old_loose = new_loose = partial = ambiguous = conflicts = improved = 0
        guaranteed = min(n, step) <= width
        for ids in groups.values():
            p = distributions[ids[0]]
            possible = actual[ids]
            estimate = Sheet.write(p, step, width)
            old = np.minimum(
                (on @ np.array([estimate.bounds(a, b) for a, b in runs]))[:, 1], p.sum()
            )
            lo, hi = (on @ np.array([sharp(estimate, width, a, b) for a, b in runs])).T
            hi = np.minimum(hi, p.sum())
            best = possible.max(axis=0)
            check(np.array_equal(lo, possible.min(axis=0)))
            check((best <= hi).all() and (hi <= old).all())
            # At coarser overlong cells the envelope can be loose. In this
            # reference computation each relaxation also refines monotonically.
            check((hi <= prev[ids]).all())
            prev[ids] = hi
            common = np.any((possible == best).all(axis=1))
            if guaranteed:
                check(common and np.array_equal(options(upper_law(p, step, width)), best))
                check(np.array_equal(hi, best))
            conflicts += int(not common)
            old_loose += int((old > best).sum())
            new_loose += int((hi > best).sum())
            improved += int((hi < old).sum())
            partial += int(((hi < old) & (hi > best)).sum())
            ambiguous += int((lo < best).sum())
        results.append(
            dict(
                words=n,
                width=width,
                weight=weight,
                step=step,
                guaranteed=int(guaranteed),
                laws=len(distributions),
                records=len(groups),
                conflicts=conflicts,
                classified=len(distributions) * (1 << n),
                queries=len(groups) * (1 << n),
                ambiguous=ambiguous,
                old_loose=old_loose,
                loose=new_loose,
                improved=improved,
                partial=partial,
            )
        )
    check(np.array_equal(prev, actual))
    return results
