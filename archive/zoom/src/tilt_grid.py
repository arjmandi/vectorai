"""Integer increments over receipt prefixes, prices and possible terminal choices."""

from dataclasses import dataclass

import numpy as np

from .beacon import require, strength
from .beacon_field import PRICES
from .beacon_stats import QUALITY
from .tilt import FEES, GOALS, SLOPES, line, weights

SCALE = 1 << 36


def grades(book):
    """One exact difference vector for every possible terminal action on each design row."""
    ref = book.winner * 2 + 1
    i = np.arange(book.n)
    f = book.quality * SCALE
    require(
        book.n <= 8192 and np.isfinite(f).all() and (f == np.floor(f)).all(),
        "Design grades outside exact integer scale",
    )
    scores = f.astype(np.int64)
    reply = book.truth.astype(np.int64) * SCALE
    diff = scores - scores[i, ref, None]
    source = reply - reply[i, ref, None]
    d = np.stack(
        (diff, source, diff * book.flags[:, None, 2], diff * book.flags[:, None, 3]), axis=2
    )
    return np.concatenate((d, np.abs(d)), axis=2)


@dataclass(frozen=True)
class Events:
    n: int
    counts: np.ndarray
    step: np.ndarray
    level: np.ndarray
    row: np.ndarray
    values: np.ndarray
    base: np.ndarray
    width: int
    depth: int

    def accumulate(self, risk, fees=FEES):
        require(
            risk.shape == (self.n,)
            and np.isfinite(risk).all()
            and np.min(risk) >= 0
            and fees[0] < 0
            and np.all(np.diff(fees) > 0),
            "Bad interval support",
        )
        last = np.searchsorted(fees, risk, side="left") - 1
        table = np.zeros((len(fees), self.width, self.depth, 10), np.int64)
        np.add.at(table, (last[self.row], self.step, self.level), self.values)
        for k, output in [(2, table), (1, table[:, ::-1]), (0, table[::-1])]:
            np.cumsum(output, axis=k, out=output)
        table += self.base
        return table

    def metrics(self, risk, fees=FEES):
        v = self.accumulate(risk, fees)
        changes = v[..., 2:6]
        absolute = v[..., 6:]
        require(
            (np.abs(changes) <= absolute).all()
            and (absolute <= self.counts * SCALE).all()
            and v[..., :2].min() >= 0
            and v[..., 0].max() <= 8 * self.n
            and np.all(np.diff(v[..., 0], axis=0) <= 0)
            and np.all(np.diff(v[..., 0], axis=1) <= 0)
            and np.all(v[..., :2] == v[:, :, :1, :2]),
            "Inconsistent path totals",
        )
        return Table(v, self.counts)


def events(book, y, raw, x, prob, clock, u, v, continuation=PRICES, slopes=SLOPES):
    """Enumerate bonus levels only. All pairs of prices are scored by one range update."""
    rank, length = line(x.est, prob, clock, u, v, continuation)
    w = weights(x.est.order, u, v)
    score = strength(y, raw)
    n = book.n
    i = np.arange(n)
    size = len(slopes)
    require(
        np.all(np.diff(slopes) > 0)
        and np.all(np.diff(continuation) > 0)
        and size > 0
        and len(continuation) > 0
        and (book.fees == np.floor(book.fees)).all(),
        "Grid",
    )
    z = grades(book)
    cases = np.arange(n)[:, None]
    best = np.full((n, size), -np.inf)
    winner = np.full((n, size), 8)
    prev = np.zeros((n, size, 10), np.int64)
    prev[:, :, 2:] = z[i, 2 * x.pointer, None, :]
    free = prev[:, 0].sum(0)
    steps = []
    levels = []
    rows = []
    increments = []
    for k in range(8):
        j = rank[:, k]
        alt = score[i, j, None] + np.log(w[i, j, None]) * np.asarray(slopes)
        better = (alt > best) | ((alt == best) & (j[:, None] < winner))
        best = np.maximum(alt, best)
        winner = np.where(better, j[:, None], winner)
        require(np.all(np.diff(w[cases, winner], axis=1) >= 0), "Nonmonotone final weight")
        now = prev.copy()
        now[:, :, 0] += 1
        now[:, :, 1] += book.fees[i, j, None].astype(np.int64)
        now[:, :, 2:] = z[cases, 2 * winner + 1, :]
        delta = now - prev
        delta[:, 1:] = delta[:, 1:] - delta[:, :-1]
        keep = delta.any(2) & (length[:, k, None] > 0)
        require(np.max(keep.sum(1)) <= 7, "Too many terminal bonus events")
        row, col = np.nonzero(keep)
        rows.append(row)
        levels.append(col)
        steps.append(length[row, k] - 1)
        increments.append(delta[row, col])
        prev = now
    return Events(
        n,
        book.flags.sum(0),
        np.concatenate(steps),
        np.concatenate(levels),
        np.concatenate(rows),
        np.vstack(increments),
        free,
        len(continuation),
        size,
    )


@dataclass(frozen=True)
class Table:
    data: np.ndarray
    counts: np.ndarray

    def select(self, offset, only_start):
        """Generate one deterministic choice per criterion, breaking ties in grid order."""
        v = self.data[: 1 if only_start else None, :, : None if offset else 1]
        shape = v.shape[:3]
        grid = v.reshape(-1, 10)
        reads, tokens = grid[:, :2].T
        diff = grid[:, 2:6]
        absolute = grid[:, 6:]
        scale = self.counts * SCALE
        d = diff / scale
        worst = d.min(1)
        margin = ((diff - 0.25 * absolute) / scale).min(1)
        ok = (100 * diff >= -scale).all(1)
        guard = (100 * (4 * diff - absolute) >= -4 * scale).all(1)
        cheap = reads <= self.counts[0]
        require(np.all(~guard | ok), "Non-nested design gates")
        summary = dict(
            points=len(reads),
            point_pass=int(ok.sum()),
            guard_pass=int(guard.sum()),
            cheap=int(cheap.sum()),
            point_cheap=int((ok & cheap).sum()),
            guard_cheap=int((guard & cheap).sum()),
        )
        f1 = d[:, 0]
        start = (reads, tokens, -worst, -f1)
        ranks = [
            start,
            start,
            (tokens, reads, -worst, -f1),
            (-worst, -f1, reads, tokens),
            (-f1, -worst, reads, tokens),
        ]
        selected = []
        for tag, valid, criteria in zip(GOALS, [guard, ok, ok, cheap, cheap], ranks, strict=True):
            met = bool(valid.any())
            use = np.flatnonzero(valid) if met else np.arange(len(reads))
            for cost in criteria if met else start:
                current = cost[use]
                use = use[current == current.min()]
                if len(use) == 1:
                    break
            j = use[0]
            a, b, c = np.unravel_index(j, shape)
            selected.append(
                dict(
                    tag=tag,
                    met=int(met),
                    start=int(a),
                    step=int(b),
                    tilt=int(c),
                    reads=float(reads[j] / self.counts[0]),
                    tokens=float(tokens[j] / self.counts[0]),
                    **{k: float(d[j, index]) for index, k in enumerate(QUALITY)},
                    **{
                        "abs_" + k: float(absolute[j, index] / scale[index])
                        for index, k in enumerate(QUALITY)
                    },
                    worst=float(worst[j]),
                    margin=float(margin[j]),
                )
            )
        return summary, selected


def preference(r):
    cheap = (r["reads"], r["tokens"])
    hard = (-r["worst"], -r["f1_delta"])
    if not r["met"]:
        return (1, *cheap, *hard)
    if r["tag"] in ("guard", "point", "tokens"):
        return (0, *(cheap[::-1] if r["tag"] == "tokens" else cheap), *hard)
    return (0, *(hard[::-1] if r["tag"] == "mean" else hard), *cheap)
