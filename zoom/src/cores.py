"""Lock explicit scored phrases before re-optimizing a short view."""

from dataclasses import dataclass

import numpy as np

from .core_kernel import kernel
from .witness import chunks, closure, feasible, mask


def identify(lengths, old, u, g, width):
    """One best designated phrase per previously touched sentence, ties by position."""
    n = len(u)
    if (
        width < 1
        or np.asarray(lengths).ndim != 1
        or not np.issubdtype(np.asarray(lengths).dtype, np.integer)
        or np.sum(lengths) != n
        or np.min(lengths) < 1
        or len(g) != n - 1
    ):
        raise ValueError("Check original sentence lengths or phrase width")
    chosen = mask(n, old)
    sid = np.repeat(np.arange(len(lengths)), lengths)
    result = []
    for j in np.unique(sid[chosen]):
        runs = chunks(np.flatnonzero(chosen & (sid == j)))
        k = min(width, max(map(len, runs)))
        best = None
        for seq in runs:
            for a in seq[: max(0, len(seq) - k + 1)]:
                b = a + k
                score = float(np.sum(u[a:b]) + np.sum(g[a : b - 1]))
                if not np.isfinite(score):
                    raise ValueError("Invalid credit")
                if best is None or score > best[0]:
                    best = score, int(a), int(b)
        result.append(best[1:])
    return result


def earned(sections, selected):
    z = set(selected)
    return sum(all(i in z for i in range(a, b)) for a, b in sections)


@dataclass(frozen=True)
class Decision:
    ids: list
    cores: int
    value: float
    states: int
    shortcut: str


def plan(scope, core, u, g, cap, runs, minimum, fee, target, required=(), original=None, fast=True):
    """Primary objective counts complete requested intervals. Secondary uses a ratio
    unless original addresses are supplied, in which case maximize old word count.
    """
    needed = mask(scope.n, required)
    u = np.asarray(u, float)
    g = np.asarray(g, float)
    at = np.zeros(scope.n, int)
    anchors = needed.copy()
    for a, b in core:
        if not (0 <= a < b <= scope.n) or at[b - 1]:
            raise ValueError("Require one nonempty phrase per endpoint")
        at[b - 1] = b - a
        anchors[a:b] = True
    ratio = original is None
    if not ratio:
        u = mask(scope.n, original).astype(float)
        g = np.zeros(scope.n - 1)
        fee = 0.0
    if fast:
        bound = anchors if ratio else (needed | (u > 0))
        fixed = closure(scope, np.flatnonzero(bound))
        if feasible(fixed, cap, runs, minimum):
            if ratio:
                opt = scope.select(u, g, cap, runs, minimum, target, fee, fixed)
                assert earned(core, opt[0]) == len(core)
                return Decision(opt[0], len(core), opt[1], opt[3], "fixed")
            if earned(core, fixed) == len(core):
                return Decision(fixed, len(core), float(u.sum()), 0, "closure")
    selected, num, v, visits = kernel().optimize(
        u, g, at, needed, scope.right, scope.left, cap, runs, minimum, fee, target, ratio
    )
    if (
        scope.omitted(selected)
        or not feasible(selected, cap, runs, minimum)
        or not mask(scope.n, selected)[needed].all()
        or earned(core, selected) != num
    ):
        raise ArithmeticError("Invalid anchor certificate")
    return Decision(selected, num, v, visits, "path")
