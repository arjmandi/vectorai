"""What is observable from gradients of a four-source response surface?"""

from collections import deque
from fractions import Fraction as F
from itertools import combinations
from math import prod

ZERO = (F(0),) * 4
ONE = (F(1),) * 4
HALF = (F(1, 2),) * 4
ORDERED = (ZERO, (F(0), *HALF[1:]), (F(1), *HALF[1:]), ONE)
TURN = (ZERO, HALF, (F(1), *HALF[1:]), ONE)
GRID = (ZERO, (F(1), *ZERO[1:]), (F(1), *HALF[1:]), (F(0), *ONE[1:]))
RATIONAL = (
    ZERO,
    (F(3, 8), *ONE[1:]),
    (F(5, 6), F(1, 7), F(1, 7), F(1, 7)),
    (F(1), F(2, 3), F(2, 3), F(2, 3)),
)
STARS = (0, 6, 7, 8, 9)


def corner(k):
    if not 0 <= k < 16:
        raise ValueError("Check screen ID")
    return tuple(F(k >> i & 1) for i in range(4))


def ternary(index):
    if not 0 <= index < 81:
        raise ValueError("Check site")
    return tuple(F(index // 3**i % 3, 2) for i in range(4))


def line(n):
    if n < 1:
        raise ValueError("Check number of sites")
    return tuple((F(i, n - 1),) * 4 for i in range(n)) if n > 1 else (HALF,)


def designs():
    return dict(
        d1=line(1),
        d2=line(2),
        d3=line(3),
        d4=line(4),
        turn=TURN,
        ordered=ORDERED,
        grid=GRID,
        rational=RATIONAL,
        corners=tuple(map(corner, STARS)),
    )


def measure(p, i, s):
    if not (len(p) == 4 and 0 <= i < 4 and 0 <= s < 16):
        raise ValueError("Check field coordinates")
    return (1 if s >> i & 1 else -1) * prod(
        (x if s >> j & 1 else 1 - x) for j, x in enumerate(p) if j != i
    )


def gradients(points):
    """Gradient matrix for unknowns v(1)-v(0), ..., v(15)-v(0)."""
    if not points or any(len(p) != 4 or any(not 0 <= x <= 1 for x in p) for p in points):
        raise ValueError("Check all probabilities")
    return [[F(measure(p, i, s)) for s in range(1, 16)] for p in points for i in range(4)]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def mm(a, b):
    bt = transpose(b)
    return [[dot(row, col) for col in bt] for row in a]


def transpose(a):
    return list(map(list, zip(*a, strict=True)))


def eye(n):
    return [[F(i == j) for j in range(n)] for i in range(n)]


def reduce(a):
    """Return original pivot columns, transformed matrix and row operator."""
    n = len(a)
    k = len(a[0])
    x = [list(map(F, r)) + t for r, t in zip(a, eye(n), strict=True)]
    keep = []
    for j in range(k):
        h = len(keep)
        choice = next((i for i in range(h, n) if x[i][j]), None)
        if choice is None:
            continue
        x[h], x[choice] = x[choice], x[h]
        x[h] = [v / x[h][j] for v in x[h]]
        for i in range(n):
            if i != h and x[i][j]:
                x[i] = [s - x[i][j] * u for s, u in zip(x[i], x[h], strict=True)]
        keep.append(j)
    return keep, [r[:k] for r in x], [r[k:] for r in x]


def inv(a):
    keep, _, op = reduce(a)
    if len(keep) != len(a) or len(a[0]) != len(a):
        raise ValueError("Expected invertible matrix")
    return op


def left(a):
    """Independent rational calculation of the least-squares map A^+."""
    cols, flat, _ = reduce(a)
    # A = B C with B tall of full column rank, C wide of full row rank.
    b = [[row[i] for i in cols] for row in a]
    c = flat[: len(cols)]
    if not cols or mm(b, c) != a:
        raise ArithmeticError("Incorrect factorization")
    bt, ct = transpose(b), transpose(c)
    return mm(mm(ct, inv(mm(c, ct))), mm(inv(mm(bt, b)), bt))


def best(a):
    """Minimum row l1 norms when A has one more observation than unknowns."""
    d = len(a[0])
    cols, mat, op = reduce(transpose(a))
    if len(a) != d + 1 or len(cols) != d:
        raise ValueError("Need one redundant measurement and full rank")
    spare = next(i for i in range(d + 1) if i not in cols)
    direction = [F(0)] * (d + 1)
    direction[spare] = F(1)
    for k, i in enumerate(cols):
        direction[i] = -mat[k][spare]

    def solve(s):
        w = [F(0)] * (d + 1)
        for k, i in enumerate(cols):
            w[i] = op[k][s]
        options = {-x / y for x, y in zip(w, direction, strict=True) if y}
        trial = ([x + t * y for x, y in zip(w, direction, strict=True)] for t in options)
        return min(trial, key=lambda x: (sum(map(abs, x)), sum(v * v for v in x), tuple(x)))

    b = [solve(s) for s in range(d)]
    if mm(b, a) != eye(d):
        raise ArithmeticError("Invalid left inverse")
    return b


def star(keys, return_map=False):
    """Graph distances from the anchor and a shortest integration rule."""
    nodes = set(keys)
    if any(not 0 <= x < 16 for x in nodes):
        raise ValueError("Invalid corner")
    distance = {0: 0}
    queue = deque([0])
    if return_map:
        rows = {0: [F(0)] * (4 * len(keys))}
    while queue:
        s = queue.popleft()
        for k in range(4):
            t = s ^ (1 << k)
            if t in distance or (s not in nodes and t not in nodes):
                continue
            distance[t] = distance[s] + 1
            if return_map:
                pos = keys.index(s if s in nodes else t)
                rows[t] = list(rows[s])
                rows[t][4 * pos + k] += 1 if t > s else -1
            queue.append(t)
    if len(distance) < 16:
        return None
    if return_map:
        return [rows[k] for k in range(1, 16)]
    return max(distance.values())


def norm(rows):
    return max(sum(map(abs, row)) for row in rows)


def corner_counts(k):
    if not 0 <= k <= 16:
        raise ValueError("Invalid order")
    all_sets = [star(p) for p in combinations(range(16), k)]
    valid = [x for x in all_sets if x is not None]
    smallest = min(valid) if valid else 0
    return dict(
        sites=k, total=len(all_sets), identified=len(valid), gain=smallest, optimal=valid.count(4)
    )
