"""Bounds for any stopping time along a closed full-reader trajectory."""

from dataclasses import dataclass

import numpy as np

from .guten import check

SCALE = 2048
EPS = (0.0, 0.01)
GUARD = 1.0e-8
METRICS = ("f1", "source", "late", "hard")
BITS = (*METRICS, "gain", "price")
LIMIT = 1535


def mixture_slope(envelope):
    """For x in [0,1] only the best chord leaving depth zero can bind."""
    check(envelope.ndim == 2 and envelope.shape[1] >= 2 and np.isfinite(envelope).all())
    start = envelope[:, 0]
    best = np.max((envelope[:, 1:] - start[:, None]) / np.arange(1, envelope.shape[1]), axis=1)
    return start, np.maximum(0.0, best)


def schedule(table, cluster, weights, bill):
    """Return one row of burst-event indices for every replicated queue, padded by its last event."""
    rows = len(weights)
    check(weights.ndim == 2 and bill.shape == (rows,) and bill.dtype.kind in "iu")
    check((weights >= 0).all() and weights.dtype.kind in "iu" and (bill > 0).all())
    start = table.start[:-1]
    length = np.diff(table.start)
    owner = cluster[table.question[start]]
    check((length > 0).all() and len(start) > 0)
    # Replicating one burst p times creates p consecutive copies of all its events.
    widths = weights[:, owner] * length
    possible = widths.sum(1)
    check((possible >= bill).all())
    end = np.cumsum(widths, dtype=np.int64)
    rank = (np.cumsum(possible) - possible)[:, None] + np.minimum(
        np.arange(bill.max()), bill[:, None] - 1
    )
    pos = np.searchsorted(end, rank, side="right")
    k = pos % len(start)
    check(np.array_equal(pos // len(start), np.broadcast_to(np.arange(rows)[:, None], pos.shape)))
    ix = start[k] + (rank - end[pos]) % length[k]
    check((ix >= start[k]).all() and (ix < start[k] + length[k]).all())
    return ix


def pointwise(y, depth):
    """Upper-information witness. Zero or an observed prefix. No decrease in source correctness."""
    n, m, d = y.shape
    check(d == 4 and depth.shape == (n,) and depth.dtype.kind in "iu")
    check(
        (depth >= 0).all()
        and (depth < m).all()
        and np.isfinite(y).all()
        and y.min() >= 0
        and y.max() <= 1
    )
    w = np.arange(n)
    choice = np.zeros(n, int)
    value = y[:, 0].copy()
    for j in range(1, m):
        gain = y[:, j, 0] > value[:, 0]
        tie = (y[:, j, 0] == value[:, 0]) & (y[:, j, 1] > value[:, 1])
        pick = (j <= depth) & (y[:, j, 1] >= y[:, 0, 1]) & (gain | tie)
        choice[pick] = j
        value[pick] = y[pick, j]
    check(
        np.array_equal(value, y[w, choice]) and (choice <= depth).all() and (value >= y[:, 0]).all()
    )
    return choice, value


def masks(sums, count, reference, prices, tolerance, mix):
    """Low six bits are failed rules. High six bits fail even with slack in the reader's favor."""
    n, m, d = sums.shape
    check(d == 4 and count.shape == reference.shape == (n, d) and (count > 0).all())
    check(prices.shape == (n,) and (prices >= 0).all() and mix.shape == (n, m))
    actual = sums / count[:, None, :]
    gap = reference[:, None, :] - actual
    # Match the convention in sundew_grade.packages, with zero work qualifying on cost.
    frac = np.arange(m) / count[:, :1]
    gain = actual[:, :, 0] - mix
    raw = ((gain <= 1e-12).astype("u2") << 4) | (
        (prices[:, None] < (2.0 - 1e-10) * frac).astype("u2") << 5
    )
    easy = ((gain < -GUARD).astype("u2") << 4) | (
        (prices[:, None] + GUARD < 2.0 * frac).astype("u2") << 5
    )
    for j in range(4):
        raw |= (gap[:, :, j] > tolerance + 1e-12).astype("u2") << j
        easy |= (gap[:, :, j] > tolerance + GUARD).astype("u2") << j
    check((raw & easy == easy).all())
    return raw | (easy << 6)


def encode(flags, bill):
    """Store a new mark only when at least one of the conditions changes."""
    n, m = flags.shape
    check(0 < n and len(bill) == n and (bill >= 0).all() and (bill < m).all() and m <= 65535)
    change = np.ones((n, m), bool)
    change[:, 1:] = flags[:, :-1] != flags[:, 1:]
    i, j = np.nonzero(change & (np.arange(m) <= bill[:, None]))
    return np.bincount(i, minlength=n), j.astype("u2"), flags[i, j].astype("u2")


@dataclass(frozen=True)
class Runs:
    case: np.ndarray
    begin: np.ndarray
    end: np.ndarray
    raw: np.ndarray
    easy: np.ndarray
    offset: np.ndarray

    @classmethod
    def from_code(cls, code, bill):
        number, start, flags = code
        n = len(bill)
        check(number.shape == (n,) and np.all(number > 0))
        check(start.ndim == 1 and flags.shape == start.shape and flags.max() < 4096)
        check(all(a.dtype.kind in "iu" for a in code))
        ix = np.repeat(np.arange(n), number.astype(int))
        check(len(ix) == len(start))
        off = np.cumsum(number, dtype=int) - number.astype(int)
        first = start.astype(int)
        check((first[off] == 0).all() and (first <= bill[ix]).all())
        last = np.r_[first[1:] - 1, bill[-1]]
        last[off[1:] - 1] = bill[:-1]
        check((first <= last).all())
        raw = flags & 63
        easy = flags >> 6
        check((raw & easy == easy).all())
        return cls(ix, first, last, raw, easy, off)

    def exists(self, relax=False, skip=0):
        v = self.easy if relax else self.raw
        valid = (v & (63 ^ skip)) == 0
        return np.logical_or.reduceat(valid, self.offset)

    def totals(self, number, limit=LIMIT, relax=False):
        """Counts of valid draws for every common quota, with exact floor rounding."""
        legal = (self.easy if relax else self.raw) == 0
        take = legal & (self.case > 0)
        n = number[self.case[take]].astype(int)
        low = (SCALE * self.begin[take] + n - 1) // n
        stop = (SCALE * (self.end[take] + 1) + n - 1) // n
        check((low <= stop).all())
        begin = np.bincount(np.minimum(limit + 1, low), minlength=limit + 2)
        finish = np.bincount(np.minimum(limit + 1, stop), minlength=limit + 2)
        ans = np.cumsum(begin - finish)[:-1]
        check((ans >= 0).all() and (ans < len(number)).all())
        return ans

    def valid_intervals(self, row=0):
        valid = (self.case == row) & (self.raw == 0)
        out = []
        for a, b in zip(self.begin[valid], self.end[valid], strict=True):
            if out and out[-1][1] == a - 1:
                out[-1] = (out[-1][0], int(b))
            else:
                out.append((int(a), int(b)))
        return out


def larger(total, bill, count, reference, price, tolerance):
    """Extending by q calls improves any one numerator by at most q."""
    check(count.shape == total.shape == reference.shape and count.shape[1] == 4)
    check(np.all(count > 0) and bill.shape == price.shape == (len(total),))
    need = (reference - tolerance - GUARD) * count - total
    extra = np.maximum(1, np.ceil(need.max(1)).astype(int))
    cap = np.floor(0.5 * count[:, 0] * (price + GUARD)).astype(int)
    return cap, extra, (cap > bill), (cap >= bill + extra)
