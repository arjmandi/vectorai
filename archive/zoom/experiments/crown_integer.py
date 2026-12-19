"""Independent exact-integer audit. Enumerate interval probabilities and every switch."""

from collections import Counter
from itertools import product

import numpy as np

from src.crown import exact
from src.vertex_study import verify

from .common import write


def prefixes(a, b):
    # Enumerate all starts for a new last interval. No pending state.
    f = [[1, 0, 0, 0]]
    for j, end in enumerate(b):
        row = f[-1].copy()
        for i in range(j + 1):
            t = a[i] * end
            for k, v in enumerate(f[i]):
                row[min(3, k + 1)] += v * t
        f.append(row)
    return f


def terms(a, b, w):
    n = len(a)
    pre = prefixes(a, b)
    post = prefixes(b[::-1], a[::-1])[::-1]
    if pre[-1] != post[0]:
        raise ArithmeticError("Distributions disagree")
    # Weights are proportional to pi_c / Z_c. A common positive multiple is immaterial.
    d = [
        [a[i] * sum(t * w[min(2, k + h)] for k, t in enumerate(pre[i])) for h in range(3)]
        for i in range(n)
    ]
    base = [[v[0], v[1], v[2] + v[3]] for v in post[1:]]
    r = [[b[j] * t for t in entry] for j, entry in enumerate(base)]
    delta = [[x[1] - y[1], x[2] - y[2]] for x, y in zip(base[:-1], base[1:], strict=True)]
    if not all(q[0] > 0 and q[1] >= 0 for q in delta) or any(
        x[0] * y[1] > y[0] * x[1] for x, y in zip(delta[:-1], delta[1:], strict=True)
    ):
        raise ArithmeticError("Slope ratio was not monotone")
    # Direct sum over all endpoint pairs and count combinations.
    values = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            values[i][j] = (
                a[i]
                * b[j]
                * sum(
                    p * t * w[min(2, k + h)]
                    for k, p in enumerate(pre[i])
                    for h, t in enumerate(post[j + 1])
                )
            )
            if values[i][j] != sum(x * y for x, y in zip(d[i], r[j], strict=True)):
                raise ArithmeticError("Wrong reduction")
    return d, r, np.array(delta, dtype=object).reshape(-1, 2), values


def verify_case(a, b, w):
    n = len(a)
    d, r, delta, values = terms(a, b, w)
    report = exact(d, r, delta)
    choice = max((values[i][j], i - j, -i, i, j + 1) for i in range(n) for j in range(i, n))
    if (report["i"], report["stop"]) != choice[-2:] or report["violations"]:
        raise ArithmeticError("Incorrect exact winner or envelope")
    total = Counter(
        cases=1,
        intervals=n * (n + 1) // 2,
        scored=report["pairs"],
        tied=int(sum(c == choice[0] for i, row in enumerate(values) for c in row[i:]) > 1),
        splits=report["doubles"],
        zero=0,
        one=0,
        two=0,
        comparisons=report["comparisons"],
        slopes=report["slope_tests"],
    )
    for k in range(1, n):
        for i in range(k):
            keep = [values[k][j] >= values[i][j] for j in range(k, n)]
            flips = sum(v != t for v, t in zip(keep[:-1], keep[1:], strict=True))
            if flips > 2:
                raise ArithmeticError("More than two order changes")
            total[("zero", "one", "two")[flips]] += 1
    return total


def grid():
    for n in range(1, 6):
        for s in product((1, 2), repeat=2 * n):
            for w in product((0, 1), repeat=3):
                if any(w[:n]):
                    yield s[:n], s[n:], w


def random_cases(seed=232887, size=3500):
    rng = np.random.default_rng(seed)
    for k in range(size):
        n = 6 + k % 7
        a, b = rng.integers(1, 6, size=(2, n)).tolist()
        u = rng.integers(0, 20, size=3).tolist()
        if k % 4 == 0:
            u = [int(rng.integers(0, 10)), int(rng.integers(100, 3000)), 1]
        if k % 4 == 1:
            u = [int(rng.integers(0, 10000)), int(rng.integers(0, 100)), 1]
        if not any(u):
            u[2] = 1
        yield a, b, u


def main():
    verify("CROWN-PLAN.sha256")
    verify("CROWN-EXACT.sha256")
    outcomes = []
    witnesses = []
    for kind, stream in (("exhaustive", grid()), ("random", random_cases())):
        block = Counter()
        for a, b, w in stream:
            audit = verify_case(a, b, w)
            if audit["splits"] and len(witnesses) < 4:
                witnesses.append(
                    dict(
                        n=len(a),
                        a=" ".join(map(str, a)),
                        b=" ".join(map(str, b)),
                        w=" ".join(map(str, w)),
                        splits=audit["splits"],
                    )
                )
            block.update(audit)
        outcomes.append(dict(family=kind, **block))
        print(kind, dict(block), flush=True)
    write("crown_integers", outcomes)
    if not witnesses:
        raise ArithmeticError("Two-switch branch not yet exercised")
    write("crown_examples", witnesses)


if __name__ == "__main__":
    main()
