"""Exact interval pruning for a bounded correction to each title pair's score."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Verdict:
    winner: np.ndarray
    reads: np.ndarray
    upper_gap: np.ndarray


def residual(score, limit, scale, center, shape):
    if not (np.isfinite(limit + scale + center) and limit >= 0 and scale >= 0):
        raise ValueError("Invalid correction width or parameters")
    value = (np.asarray(score, dtype="d") - center) * scale
    if shape == "tanh":
        return 0.5 * limit * (np.tanh(2 * value / max(limit, 1e-12)) - 1)
    if shape == "clip":
        return np.clip(value - 0.5 * limit, -limit, 0)
    if shape == "log":
        return np.maximum(-np.logaddexp(-value, 0), -limit)
    raise ValueError(shape)


def solve(prior, lengths, read, limit, schedule=()):
    """Request corrections only while uninspected scores might overturn the best.
    Optional schedule specifies increasing cumulative batch boundaries.
    """
    s = np.asarray(prior, dtype="d")
    n = np.asarray(lengths)
    if (
        s.ndim != 2
        or not s.shape[1]
        or n.shape != (len(s),)
        or not np.issubdtype(n.dtype, np.integer)
        or (n < 1).any()
        or (n > s.shape[1]).any()
        or not np.isfinite(s).all()
        or (np.diff(s, axis=1) > 0).any()
        or not np.isfinite(limit)
        or limit < 0
    ):
        raise ValueError("Invalid sorted scores, candidate counts or budget")
    rows, k = s.shape
    w = np.zeros(rows, int)
    count = np.zeros(rows, int)
    certificate = np.full(rows, np.inf)
    if k == 1:
        return Verdict(w, count, certificate)
    multi = n > 1
    certificate[multi] = s[multi, 0] - s[multi, 1] - limit
    active = np.flatnonzero(certificate < 0)
    best = np.full(rows, -np.inf)
    stops = list(schedule)
    if any(type(x) is not int or x <= 0 for x in stops) or sorted(set(stops)) != stops:
        raise ValueError("Expected increasing positive boundaries")
    cuts = [min(z, k) for z in stops if z < k]
    cuts += list(range((cuts[-1] if cuts else 0) + 1, k + 1)) if not stops or stops[-1] < k else [k]
    a = 0
    for b in cuts:
        if not len(active):
            break
        j = np.arange(a, b)
        which, offset = np.nonzero(j[None, :] < n[active, None])
        q, col = active[which], j[offset]
        observed = np.asarray(read(q, col), float)
        if (
            observed.shape != q.shape
            or not np.isfinite(observed).all()
            or ((observed > 0) | (observed < -limit)).any()
        ):
            raise ValueError("A correction is outside its promised interval")
        matrix = np.full((len(active), b - a), -np.inf)
        matrix[which, offset] = s[q, col] + observed
        local = matrix.argmax(1)
        value = matrix[np.arange(len(active)), local]
        better = value > best[active]
        w[active[better]] = a + local[better]
        best[active] = np.maximum(best[active], value)
        count[active] = np.minimum(b, n[active])
        certificate[active] = np.inf
        remain = active[n[active] > b]
        if len(remain):
            certificate[remain] = best[remain] - s[remain, b]
        active = remain[certificate[remain] < 0]
        a = b
    return Verdict(w, count, certificate)


def simulate(prior, score, lengths, limit, scale, center, shape):
    raw = residual(score, limit, scale, center, shape)
    if raw.shape != np.shape(prior):
        raise ValueError("One correction per proposal required")
    result = solve(prior, lengths, lambda q, j: raw[q, j], limit)
    masked = np.where(
        np.arange(raw.shape[1])[None, :] < np.asarray(lengths)[:, None],
        np.asarray(prior) + raw,
        -np.inf,
    )
    if not np.array_equal(result.winner, masked.argmax(1)):
        raise ArithmeticError("Pruning changed the exhaustive winner")
    return result
