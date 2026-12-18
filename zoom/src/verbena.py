"""Independent arithmetic and public interface for bounded, nested voting."""

from itertools import product
from math import lcm
from operator import index

from .guten import check
from .native import extension

CAP = 16
UNIT = lcm(*range(1, 2 * CAP + 1))


def solver(weights, links, cap=CAP):
    lib = extension("verbena")
    check(lib.unit == UNIT)
    return lib.Ballot(weights, *links, cap)


def atoms(tokens, code, cap=CAP):
    """The dictionary is populated only as answers arrive. Its numbering has no meaning."""
    used = {}
    out = []
    for token in tokens[:cap]:
        k = used.get(token, 0)
        used[token] = k + 1
        out.append(code.setdefault((token, k), len(code)))
    return tuple(sorted(out))


def dice(first, second):
    if not first or not second:
        return 0
    check(max(len(first), len(second)) <= CAP)
    return (UNIT // (len(first) + len(second))) * 2 * len(set(first).intersection(second))


def scores(answers, weights):
    check(len(answers) == len(weights) and all(0 < index(w) <= 220 for w in weights))
    return [
        sum(index(w) * dice(a, b) for b, w in zip(answers, weights, strict=True)) for a in answers
    ]


def paths(edges):
    first, second = edges
    # Last node is most significant for ties.
    for k, j, i in product(range(len(second[0])), range(len(second)), range(len(first))):
        if first[i][j] and second[j][k]:
            yield i, j, k


def scales(weights):
    totals = [sum(map(index, w)) for w in weights]
    check(len(totals) == 3 and all(0 < k <= 220 for k in totals))
    return tuple(totals[(i + 1) % 3] * totals[(i + 2) % 3] for i in range(3))


def oracle(answers, weights, edges):
    """Enumeration in Python integers. No use of native decisions."""
    values = [
        [scale * u for u in scores(a, w)]
        for a, w, scale in zip(answers, weights, scales(weights), strict=True)
    ]
    return max(paths(edges), key=lambda x: sum(values[j][i] for j, i in enumerate(x)))
