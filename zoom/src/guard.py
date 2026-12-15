"""Protect the fallback of an earlier proposal filter while changing the local decision."""

from dataclasses import dataclass

import numpy as np

from .duet import Rule, resolve
from .inspection_pairs import Policy, validate


@dataclass
class Protected:
    choice: np.ndarray
    small: np.ndarray
    big: np.ndarray
    checked: np.ndarray
    guard_samples: np.ndarray


def protected(prior, width, read_small, read_big, earlier: Policy, current: Rule, order="current"):
    """Read each large-model coordinate at most once in the union of two certificates.

    Defer if the earlier rule OR the current rule prefers its outside option.
    In all other cases output the current choice. The last column is outside.
    """
    base = validate(prior, width)
    size, k = base.shape
    if order not in ("earlier", "current"):
        raise ValueError("Invalid order")
    widths = np.asarray(width)
    values = np.full((size, k, 2), np.nan)
    tiny = np.zeros((size, k), bool)
    tried = np.zeros(size, bool)
    extra = np.zeros(size, int)
    choice = np.full(size, k, int)

    def lookup(rows, js, d):
        pending = np.isnan(values[rows, js, d])
        if pending.any():
            r, a, b = rows[pending], js[pending], d[pending]
            obs = np.asarray(read_big(r.copy(), a.copy(), b.copy()), float)
            if obs.shape != r.shape or not np.isfinite(obs).all():
                raise ValueError("Invalid large observation")
            values[r, a, b] = obs
        return values[rows, js, d]

    def accepts(rows):
        if not len(rows):
            return rows
        tried[rows] = True
        yes = np.zeros(size, bool)
        active = rows
        for _ in range(k * earlier.directions + 1):
            known = values[active, :, : earlier.directions]
            seen = ~np.isnan(known)
            obs = earlier.adjust(np.where(seen, known, earlier.target))
            floor = base[active] + np.where(seen, obs, -earlier.cap).max(2)
            won = floor.max(1) >= earlier.outside
            yes[active[won]] = True
            # Exhausted orientations are known losers, otherwise the prior is a ceiling.
            pos = np.where(~seen.all(2), base[active], -np.inf)
            todo = ~won & (pos.max(1) >= earlier.outside)
            if not todo.any():
                return rows[yes[rows]]
            js = pos[todo].argmax(1)
            active = active[todo]
            which = np.isnan(values[active, js, : earlier.directions]).argmax(1)
            lookup(active, js, which)
            extra[active] += 1
        raise ArithmeticError("Earlier gate exceeded its input budget")

    def decide(rows):
        if len(rows):
            r = resolve(
                np.asarray(prior)[rows],
                widths[rows],
                lambda i, j: read_small(rows[i], j),
                lambda i, j, d: lookup(rows[i], j, d),
                current,
            )
            choice[rows] = r.selected
            tiny[rows] = r.small

    ids = np.arange(size)
    if order == "earlier":
        decide(accepts(ids))
    else:
        decide(ids)
        keep = accepts(ids[choice < k])
        misses = np.ones(size, bool)
        misses[keep] = False
        choice[misses] = k
    return Protected(choice, tiny, np.isfinite(values), tried, extra)
