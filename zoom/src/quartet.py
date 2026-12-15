"""Positive residual bounds for reproducing membership in a weighted four-clique sum."""

from dataclasses import dataclass
from math import comb

import numpy as np

from .native import extension

POLICIES = ("first", "mass", "rival")


def envelope(h, tight=True):
    return extension("quartet").envelope(h, tight)


@dataclass
class Work:
    lower: np.ndarray
    upper: np.ndarray
    rows: np.ndarray
    checks: np.ndarray
    groups: np.ndarray
    fallback: np.ndarray


def solve(h, base, weight, depths, policy="mass", period=1, tight=True):
    """Match the dense upper-triangle convention and original vertex order at ties."""
    if type(period) is not int or period < 1 or period > 10000 or policy not in POLICIES:
        raise ValueError("Check expansion policy")
    k = np.asarray(depths)
    if k.ndim != 1 or k.dtype.kind not in "iu" or not len(k) or k.max() > 1024 or k.min() < 1:
        raise ValueError("Require one or more member counts")
    x = np.ascontiguousarray(h, "d")
    a = np.asarray(base, "d")
    z = np.asarray(weight, "d")
    lo, hi, bill = extension("quartet").decide(
        x, a, z, k.astype("i"), POLICIES.index(policy), period, tight
    )
    rows, checks, groups, revert = bill.T
    recheck = revert.astype(bool)
    if recheck.any():
        value = extension("pivot_law").clique(x[recheck], 4)
        lo[recheck] = hi[recheck] = a[recheck] + z[recheck, None] * value
        groups[recheck] += comb(x.shape[1], 4)
    if (lo > hi).any() or not np.isfinite(hi).all():
        raise ArithmeticError("Invalid residual envelope")
    return Work(lo, hi, rows, checks, groups, recheck)
