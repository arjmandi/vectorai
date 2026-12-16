"""Worst-case bit refinement for a known purchase problem on four sources."""

from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from math import comb
from time import perf_counter

import numpy as np

from .cube_exact import build
from .cube_solve import ARC

LADDER = (4, 8, 12, 16, 24, 32, 48, 64)
HEADER = 32


def factor(m, d):
    if not (isinstance(m, int) and isinstance(d, int) and m > 0 and 0 <= d <= m):
        raise ValueError("Check cube dimensions")
    r = (d + 1) // 2
    return d + (m - d) * (1 - F(comb(2 * r, r), 4**r))


def sign(s, x):
    return (-1) ** ((s & x).bit_count())


@lru_cache(maxsize=2)
def matrix(kind):
    if kind == "direct":
        u = np.zeros((16, 14), dtype=np.int64)
        u[2:] = np.eye(14, dtype=np.int64)
        divisor = 1
    elif kind == "field":
        u = np.zeros((16, len(ARC)), dtype=np.int64)
        for t in range(16):
            for j, (a, b) in enumerate(ARC):
                for s in range(1, 16):
                    delta = (sign(s, t) - sign(s, 1)) * (sign(s, b) - sign(s, a))
                    z, mod = divmod(3 * delta, s.bit_count())
                    if mod:
                        raise ArithmeticError("Projection denominator is insufficient")
                    u[t, j] += z
        divisor = 96
    else:
        raise ValueError("Unknown format")
    norm = np.sum(abs(u[:, None] - u[None, :]), axis=2)
    if kind == "field":
        for i in range(16):
            for j in range(16):
                if norm[i, j] != divisor * factor(4, (i ^ j).bit_count()):
                    raise ArithmeticError("Incorrect pairwise uncertainty factor")
    u.setflags(write=False)
    norm.setflags(write=False)
    return u, divisor, norm


@dataclass(frozen=True)
class Code:
    kind: str
    integers: np.ndarray
    k: int
    width: int

    @property
    def denominator(self):
        return (3 if self.kind == "direct" else 1) << self.k

    def prefix(self, widths):
        """Sender. Return no bits after the requested prefix of each row."""
        b = np.asarray(widths)
        if (
            b.dtype.kind not in "ui"
            or b.shape != (len(self.integers),)
            or b.min() < 1
            or b.max() > self.width
        ):
            raise ValueError("Check requested widths")
        return np.array(
            [
                [(int(v) + (1 << (self.width - 1))) >> (self.width - int(w)) for v in x]
                for x, w in zip(self.integers, b, strict=True)
            ],
            dtype=object,
        )


def encode(g, kind):
    raw = np.asarray(g, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != len(ARC) or not np.isfinite(raw).all() or not len(raw):
        raise ValueError("Need one binary64 vector per question")
    a = np.array([[F.from_float(float(v)) for v in row] for row in raw], dtype=object)
    if kind == "direct":
        w, d, _ = matrix("field")
        a = (a @ w[2:].T) / d
        a = 3 * a
    elif kind != "field":
        raise ValueError("Check format")
    denom = max(x.denominator for x in a.flat)
    k = denom.bit_length() - 1
    if 1 << k != denom or any(denom % x.denominator for x in a.flat):
        raise ArithmeticError("Scaled data must be dyadic")
    values = np.array(
        [[v.numerator * (denom // v.denominator) for v in row] for row in a], dtype=object
    )
    width = 1 + max((x if x >= 0 else ~x).bit_length() for x in values.flat)
    if k >= 65536 or width >= 65536:
        raise ValueError("Outside header range")
    return Code(kind, values, k, width)


def box(prefix, width, b):
    """Receiver. Return twice the midpoints and twice the radii."""
    p = np.asarray(prefix, dtype=object)
    b = np.asarray(b)
    if (
        p.ndim != 2
        or not p.size
        or b.shape != (len(p),)
        or b.dtype.kind not in "iu"
        or not 1 <= b.min() <= b.max() <= width
    ):
        raise ValueError("Check received prefix dimensions")
    if any(v < 0 or v >= 1 << int(q) for row, q in zip(p, b, strict=True) for v in row):
        raise ValueError("Invalid transmitted bit")
    unit = np.array([1 << (width - int(x)) for x in b], dtype=object)
    return (2 * p + 1) * unit[:, None] - (1 << width) - 1, unit - 1


def choose(price, scores, budget):
    allow = np.ones_like(price, dtype=bool)
    allow[:, 0] = False
    return build(price, scores, budget, allow).choose()


@dataclass(frozen=True)
class Guard:
    selected: np.ndarray
    challenger: np.ndarray
    regret: int
    paid: int
    alternative: int
    witness: np.ndarray
    ordinary_s: float
    extra_s: float

    @property
    def stable(self):
        return np.array_equal(self.selected, self.challenger)


def certify(price, kind, center, radius, budget):
    a, _, norm = matrix(kind)
    n = len(price)
    ids = np.arange(n)
    if (
        center.shape != (n, a.shape[1])
        or radius.shape != (n,)
        or price.shape != (n, 16)
        or min(radius) < 0
    ):
        raise ValueError("Mismatched prices and coefficients")
    t0 = perf_counter()
    score = center @ a.T
    primary = choose(price, score, budget)
    x = primary.index
    t1 = perf_counter()
    gain = score - score[ids, x, None] + radius[:, None] * norm[x]
    adversary = choose(price, gain, budget)
    y = adversary.index
    # Return an attaining lattice completion of the unknown columns, even
    # when only the cheaper or lexicographically first plan can displace x.
    mix = a[y] - a[x]
    endpoint = center + np.where(mix < 0, -1, 1) * radius[:, None]
    if np.any(endpoint % 2):
        raise ArithmeticError("Witness off the integer lattice")
    witness = endpoint // 2
    actual = 2 * np.sum(witness * mix)
    if actual != adversary.utility or actual < 0:
        raise ArithmeticError("Extremal completion disagrees with bound")
    if actual == 0 and (adversary.paid, tuple(y)) > (primary.paid, tuple(x)):
        raise ArithmeticError("Incorrect ordering of tied choices")
    return Guard(
        x, y, int(actual), primary.paid, adversary.paid, witness, t1 - t0, perf_counter() - t1
    )


def transmit(code, prices, budget, adaptive):
    """Both modes stop only after proving the whole decision."""
    n, cols = code.integers.shape
    u, scale, _ = matrix(code.kind)
    stages = sorted({min(x, code.width) for x in LADDER} | {code.width})
    status = np.zeros(n, int)
    feedback = 0
    history = []
    while True:
        b = np.array([stages[i] for i in status])
        prefix = code.prefix(b)
        center, radius = box(prefix, code.width, b)
        guard = certify(prices, code.kind, center, radius, budget)
        x, y = guard.selected, guard.challenger
        if not np.all(abs(2 * guard.witness - center) <= radius[:, None]):
            raise ArithmeticError("Unattainable counterexample")
        different = x != y
        history.append(
            dict(
                round=len(history) + 1,
                label=code.kind,
                adaptive=int(adaptive),
                n=n,
                columns=cols,
                header=HEADER,
                exponent=code.k,
                width=code.width,
                bits=HEADER + int(b.sum()) * cols,
                full=HEADER + n * cols * code.width,
                feedback=feedback,
                lowest=b.min(),
                highest=b.max(),
                conflict=int(different.sum()),
                stable=int(guard.stable),
                price=guard.paid,
                adverse=guard.alternative,
                regret=guard.regret / (2 * scale * code.denominator * n),
                numerator=guard.regret,
                denominator=2 * scale * code.denominator,
                decisions=" ".join(map(str, x)),
                challenger=" ".join(map(str, y)),
                widths=" ".join(map(str, b)),
                solve_s=guard.ordinary_s,
                guard_s=guard.extra_s,
            )
        )
        if guard.stable:
            break
        change = (b < code.width) & (different if adaptive else True)
        if not np.any(change):
            raise ArithmeticError("Conflict involving only exact questions")
        status[change] += 1
        feedback += n if adaptive else 0
    tic = perf_counter()
    exact = choose(prices, code.integers @ u.T, budget)
    elapsed = perf_counter() - tic
    if not np.array_equal(exact.index, x):
        raise ArithmeticError("False certificate")
    return history, exact.index, elapsed
