"""Counterfactual quality at every attainable scheduled payment, preserving copies and hard groups."""

from dataclasses import dataclass

import numpy as np

from .guava import Bursts
from .guten import check

PANEL = 2048
TOL = (0.0, 0.01)
WIDTH = 8 * PANEL
BILLS = (960, 1280, 1472, 1504, 1535, 1664, 1775)
FLAGS = (
    "quality",
    "cheap",
    "positive",
    "both",
    "joint",
    "pass_f1",
    "pass_source",
    "pass_late",
    "pass_hard",
    "skip_price",
    "skip_groups",
    "skip_late",
    "skip_hard",
    "skip_f1",
    "skip_source",
)
DIAGNOSTIC = (
    "prefixes",
    "first",
    "last",
    "intervals",
    "price_cap",
    "required",
    "best_gap",
    "best_at",
    "best_loss_f1",
    "best_loss_source",
    "best_loss_late",
    "best_loss_hard",
    "price_slack",
)


def intervals(mask):
    """Integer half-open ranges of true entries."""
    check(mask.dtype == bool and mask.ndim == 1)
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def realize(n, total, unit=PANEL):
    check(0 < n and 0 <= total <= 8 * n)
    return np.minimum(n * np.arange(8 * unit + 1, dtype="i8") // unit, total)


def ordinary(ranges, n, total, unit=PANEL):
    check(0 < n and 0 <= total <= 8 * n)
    check(ranges.ndim == 2 and ranges.shape[1] == 2 and ranges.dtype.kind == "i")
    check(
        (ranges >= 0).all()
        and (ranges[:, 0] < ranges[:, 1]).all()
        and (ranges[:, 1] <= total + 1).all()
    )
    q = (ranges.astype("i8") * unit + n - 1) // n
    q[ranges[:, 1] == total + 1, 1] = 8 * unit + 1
    return q[q[:, 0] < q[:, 1]]


def frontier(panel, n, m):
    """Upper concave envelope of depth maxima, allowing an unused balance."""
    check(panel.shape == (9,) and np.isfinite(panel).all() and n > 0 and 0 <= m <= 8 * n)
    hull = []
    for j, f in enumerate(np.maximum.accumulate(panel)):
        while len(hull) > 1:
            (left, u), (k, v) = hull[-2:]
            if (v - u) * (j - k) > (f - v) * (k - left):
                break
            hull.pop()
        hull.append((j, f))
    a, b = np.array(hull).T
    return np.interp(np.arange(m + 1), a * n, b)


@dataclass
class Chain:
    starts: np.ndarray
    owners: np.ndarray
    initial: np.ndarray
    changes: np.ndarray

    @classmethod
    def make(cls, bids, depth, outcomes, cluster, groups):
        n, width = bids.shape
        check(width == 8 and outcomes.shape == (n, 9, 4) and cluster.shape == (n,))
        check((cluster >= 0).all() and (cluster < groups).all())
        path = Bursts.make(bids, depth)
        initial = np.zeros((groups, 4), "d")
        np.add.at(initial, cluster, outcomes[:, 0])
        step = path.step
        ids = path.question
        inc = outcomes[ids, step + 1] - outcomes[ids, step]
        check(np.isfinite(initial).all() and np.isfinite(inc).all())
        return cls(path.start, cluster[ids[path.start[:-1]]], initial, inc)

    def totals(self, w):
        check(w.shape == (len(self.initial),) and w.dtype.kind == "i" and (w >= 0).all())
        copies = w[self.owners]
        length = np.diff(self.starts)
        which = np.repeat(np.arange(len(length)), copies)
        run = length[which]
        local = self.starts[which] - (np.cumsum(run) - run)
        idx = np.arange(run.sum()) + np.repeat(local, run)
        total = np.empty((1 + len(idx), 4), "d")
        total[0] = w @ self.initial
        total[1:] = self.changes[idx]
        return total.cumsum(axis=0)


def clauses(deficit, means, mix, price, n, eps):
    """Emit per-prefix indicators. Keep equality in cost and quality but not in F1 gain."""
    check(deficit.shape == means.shape and means.shape[1] == 4 and mix.shape == (len(means),))
    check(price >= 0 and n > 0 and 0 <= eps <= 1)
    cheap = price >= (2.0 - 1e-10) * (np.arange(len(means)) / n)
    positive = means[:, 0] - mix > 1e-12
    a, b, c, d = (deficit <= eps + 1e-12).T
    quality = a & b & c & d
    u = positive & cheap
    return np.stack(
        (
            quality,
            cheap,
            positive,
            quality & cheap,
            quality & u,
            a,
            b,
            c,
            d,
            quality & positive,
            a & b & u,
            a & b & d & u,
            a & b & c & u,
            b & c & d & u,
            a & c & d & u,
        )
    )


def examine(total, count, reference, prices, panel):
    n = int(count[0])
    m = len(total) - 1
    check(count.shape == (4,) and n == count[1] and n > 0 and (count >= 0).all())
    check(total.shape == (m + 1, 4) and m <= 8 * n)
    check(reference.shape == (4,) and prices.shape == (len(TOL),))
    if (count == 0).any():
        return None
    values = total / count
    check(np.isfinite(values).all() and np.isfinite(reference).all() and np.isfinite(prices).all())
    deficit = reference - values
    rival = frontier(panel, n, m)
    statistics = []
    for j, t in enumerate(TOL):
        f = clauses(deficit, values, rival, prices[j], n, t)
        both = f[FLAGS.index("joint")]
        room = f[FLAGS.index("cheap")]
        possible = f[FLAGS.index("skip_price")]
        stop = np.flatnonzero(both)
        enough = np.flatnonzero(possible)
        cap = np.flatnonzero(room)[-1]
        loss = deficit[: cap + 1].max(axis=1)
        best = int(np.argmin(loss))
        required = int(enough[0]) if len(enough) else -1
        check(bool(len(stop)) == (0 <= required <= cap))
        res = intervals(both)
        physical_first = int(stop[0]) if len(stop) else -1
        physical_last = int(stop[-1]) if len(stop) else -1
        detail = (
            len(stop),
            physical_first,
            physical_last,
            len(res),
            cap,
            required,
            loss[best],
            best,
            *deficit[best],
            cap - required if required >= 0 else np.nan,
        )
        statistics.append((f, np.array(detail, "d"), ordinary(res, n, m)))
    return values, rival, statistics


def sweep(chain, w, counts, reference, prices, panel, progress=None):
    """Aggregate across draws, saving paired article-level outcomes without any response text."""
    draws = len(w)
    check(w.shape[1] == len(chain.initial) and (w == np.floor(w)).all())
    check(counts.shape == reference.shape == (draws, 4) and panel.shape == (draws, 9))
    check(prices.shape == (draws, len(TOL)) and (counts[0] > 0).all())
    weights = w.astype(int)
    shape = (draws, len(TOL))
    valid = (counts > 0).all(axis=1)
    trace = np.full((*shape, len(DIAGNOSTIC)), np.nan, "d")
    any_stop = np.zeros((*shape, len(FLAGS)), bool)
    common = np.zeros((len(TOL), len(FLAGS), WIDTH + 1), "i")
    samples = np.full((draws, len(BILLS), 6), np.nan, "d")
    edges = []
    n_events = np.zeros(draws, "i")
    for d in range(draws):
        v = chain.totals(weights[d])
        m = len(v) - 1
        n_events[d] = m
        n = int(counts[d, 0])
        outcome = examine(v, counts[d], reference[d], prices[d], panel[d])
        check((outcome is None) == (not valid[d]))
        if outcome is None:
            continue
        scores, rival, stat = outcome
        if d == 0:
            all_scores = scores
            all_rivals = rival
            point = np.array([f for f, _, _ in stat])
        k = realize(n, m)
        k0 = k[list(BILLS)]
        samples[d] = np.column_stack([k0, scores[k0], rival[k0]])
        for t, (f, b, ranges) in enumerate(stat):
            trace[d, t] = b
            any_stop[d, t] = f.any(1)
            if d:
                # The last reachable prefix answers every larger allowance.
                common[t] += np.take(f, k, axis=1)
            if len(ranges):
                edges.extend((d, t, int(a), int(b)) for a, b in ranges)
        if progress and d % 1000 == 0:
            progress(d)
    return dict(
        valid=valid,
        counts=counts.astype("i"),
        reference=reference,
        prices=prices,
        scores=all_scores,
        rival=all_rivals,
        observed=point,
        flags=np.array(FLAGS),
        diagnostic=np.array(DIAGNOSTIC),
        trace=trace,
        possible=any_stop,
        aggregate=common,
        ordinary=np.array(edges, "i").reshape(-1, 4),
        samples=samples,
        events=n_events,
        bills=np.array(BILLS),
    )


def replay(data):
    """Reconstruct counts for all ordinary allowances by endpoints, not per-stop evaluation."""
    q = data
    draws = len(q["valid"])
    edges = q["ordinary"]
    check(np.array_equal(q["flags"], FLAGS) and np.array_equal(q["diagnostic"], DIAGNOSTIC))
    check(q["possible"].shape == (draws, len(TOL), len(FLAGS)))
    check(q["aggregate"].shape == (len(TOL), len(FLAGS), WIDTH + 1))
    check(np.all((q["aggregate"] >= 0) & (q["aggregate"] <= int(q["valid"][1:].sum()))))
    joint = FLAGS.index("joint")
    check(not q["possible"][~q["valid"]].any())
    for t, _ in enumerate(TOL):
        tmp = edges[edges[:, 1] == t]
        v = tmp[tmp[:, 0] > 0]
        if len(v):
            d, _, a, b = v.T
            check(d.max() < draws and q["valid"][d].all() and q["possible"][d, t, joint].all())
            check((a < b).all() and a.min() >= 0 and b.max() <= WIDTH + 1)
            check((d[1:] >= d[:-1]).all() and ((d[1:] != d[:-1]) | (a[1:] >= b[:-1])).all())
        diff = np.zeros(WIDTH + 2, "i")
        np.add.at(diff, v[:, 2], 1)
        np.add.at(diff, v[:, 3], -1)
        merged = diff.cumsum()
        check(merged[-1] == 0 and np.array_equal(merged[:-1], q["aggregate"][t, joint]))
        check(int(merged.max()) <= int(q["possible"][1:, t, joint].sum()))
        first = tmp[tmp[:, 0] == 0]
        original = realize(int(q["counts"][0, 0]), int(q["events"][0]))
        expected = intervals(q["observed"][t, joint, original])
        check(np.array_equal(first[:, 2:], expected))
        expected = clauses(
            q["reference"][0] - q["scores"],
            q["scores"],
            q["rival"],
            q["prices"][0, t],
            int(q["counts"][0, 0]),
            TOL[t],
        )
        check(np.array_equal(expected, q["observed"][t]))
        check(np.array_equal(q["possible"][:, t, joint], q["trace"][:, t, 0] > 0))
    return True
