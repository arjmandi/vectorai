"""Forward comparison via iteratively enclosed probabilities, counts and value vectors."""

from math import sqrt

import numpy as np
from margin_law import BUFFER, Envelope, inequalities
from relation_attention import HEADS, SIZE


def probability_box(local, valid, winner, rows, cols, gap):
    """P_b/P_w <= exp(-gap_b) and q' = P-q imply all-time probability bounds."""
    guard = gap - BUFFER
    top = np.exp(-np.logaddexp(0.0, guard))
    ix = np.arange(len(local))
    upper = np.zeros_like(local)
    upper[ix, winner] = 1.0
    upper[rows, cols] = np.maximum(top, local[rows, cols])
    total = np.bincount(rows, weights=np.exp(np.clip(-guard, -700.0, 700.0)), minlength=len(local))
    floor = np.minimum(local[ix, winner], 1.0 / (1.0 + total))
    # A saturated positive exponential is an upper-bound failure, not a finite certificate.
    floor[np.unique(rows[-guard > 700.0])] = 0.0
    floor = np.maximum(floor, 1.0 - (upper.sum(1) - 1.0))
    floor = np.clip(floor - 1e-12, 0.0, 1.0)
    upper[rows, cols] = np.minimum(upper[rows, cols], 1.0 - floor[rows])
    upper = np.where(valid, np.minimum(1.0, upper + 1e-12), 0.0)
    lower = np.zeros_like(local)
    lower[ix, winner] = floor
    return lower, upper


def count_bounds(flow, low, high):
    n = flow.segment_count
    g = flow.g.numpy()
    base = flow.rate * flow.p0.numpy()

    def inbound(a):
        pool = np.zeros((n, a.shape[1]))
        np.add.at(pool, g, a)
        return np.maximum(0.0, pool[g] - a)

    return np.maximum(base + inbound(low), 1e-30), np.maximum(base + inbound(high), 1e-30)


def retain(upper, winner, epsilon=0.005):
    """At most epsilon probability outside the retained set at each position."""
    if not 0 <= epsilon < 1:
        raise ValueError("Invalid tail allowance")
    ix = np.arange(len(upper))
    order = np.argsort(upper, axis=1, kind="stable")
    sums = np.cumsum(np.take_along_axis(upper, order, axis=1), axis=1)
    keep = np.zeros_like(upper, dtype=bool)
    np.put_along_axis(keep, order, sums > epsilon, axis=1)
    keep[ix, winner] = True
    residual = np.where(keep, 0.0, upper).sum(1)
    return keep, residual


def head_support(lines, points):
    output = np.zeros(len(lines))
    for k in range(HEADS):
        h = slice(k * SIZE, (k + 1) * SIZE)
        output += np.max(lines[:, h] @ points[:, h].T, axis=1)
    return output


def upper_trimmed(env, points, drop, lines, bias, block=128):
    """Analytic error allowance for the probability omitted from a smaller hull."""
    fallback = (lines @ (env.low + env.high) + np.abs(lines) @ (env.high - env.low)) / 2
    answer = np.empty(len(lines))
    for left in range(0, len(lines), block):
        part = slice(left, left + block)
        answer[part] = head_support(lines[part], points)
    return env.scale * (bias + (1.0 - drop) * answer + drop * fallback)


def bounds(box, focus=None):
    rows = box.rows
    out = np.full(len(box.local), np.inf)
    np.minimum.at(out, rows, box.gap)
    protected = box.passes()
    mask = np.ones(len(out), bool) if focus is None else focus
    choices, rem = retain(box.high, box.winner)
    return dict(
        n=int(mask.sum()),
        pass_count=int((protected & mask).sum()),
        gap=np.percentile(out[mask], [0, 25, 50, 75, 100]).tolist(),
        retained=int(choices[mask].sum()),
        median=int(np.median(choices[mask].sum(1))),
        tail=float(rem[mask].max()),
        winner_floor=float(box.low[mask].sum(1).mean()),
    )


class Reach:
    def __init__(self, flow):
        if flow.local.numpy().dtype != np.float64:
            raise ValueError("Use the double-precision conditional model")
        self.flow = flow
        self.local = flow.local.numpy()
        self.valid = flow.valid.numpy()
        self.ii = np.arange(len(self.local))
        self.winner, self.rows, self.cols, self.delta, minimum = inequalities(flow)
        self.wins = self.winner[self.rows]
        self.env = Envelope(flow)
        self.logs = flow.like.numpy()
        self.slots = flow.rows.numpy()
        value = flow.net.value.weight.detach().double().numpy()
        self.values = flow.directions.numpy() @ value.T
        self.forms = [self.env.form(self.delta, t) for t in (False, True)]
        first = np.minimum(
            self.env.upper(self.delta, False, minimum), self.env.upper(self.delta, True, minimum)
        )
        self.gap = minimum - first
        self.refresh()

    def refresh(self):
        self.low, self.high = probability_box(
            self.local, self.valid, self.winner, self.rows, self.cols, self.gap
        )

    def prior(self):
        floor, ceiling = count_bounds(self.flow, self.low, self.high)
        a, b, j = self.rows, self.cols, self.wins
        return self.logs[a, j] - self.logs[a, b] + np.log(floor[a, j]) - np.log(ceiling[a, b])

    def passes(self):
        good = np.ones(len(self.local), bool)
        bad = (self.gap <= BUFFER) | (
            self.local[self.rows, self.wins] <= self.local[self.rows, self.cols]
        )
        good[self.rows[bad]] = False
        return good

    def step_counts(self):
        floor = self.prior()
        for linear in (False, True):
            self.gap = np.maximum(self.gap, floor - self.env.upper(self.delta, linear, floor))
        self.refresh()

    def step_trim(self, eps=0.005):
        keep, tail = retain(self.high, self.winner, eps)
        _, idx = np.unique(self.slots[keep], return_index=True)
        points = self.values[keep][idx]
        prior = self.prior()
        active = np.flatnonzero(self.gap < 8.0)
        gain = self.gap[active]
        for m, b in self.forms:
            upper = upper_trimmed(self.env, points, float(tail.max()), m[active], b[active])
            gain = np.maximum(gain, prior[active] - upper)
        self.gap[active] = gain
        self.refresh()
        return dict(points=len(points), drop=float(tail.max()), tested=len(active))


def transform(flow):
    """Query and key for every public direction in each paid row."""

    def weight(layer):
        return layer.weight.detach().numpy()

    net = flow.net
    states = flow.directions.numpy()
    halves = np.split(weight(net.query), 2, axis=1)
    q = (
        states @ halves[0].T
        + (flow.center.numpy() @ halves[1].T + net.query.bias.detach().numpy())[:, None, :]
    )
    key = states @ weight(net.key).T
    return q / sqrt(SIZE), key
