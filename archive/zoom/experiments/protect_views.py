"""Use deadlines to protect initially weak evidence without access to the true address."""

import json
import sys
import time

import numpy as np

from src.data import OUT
from src.obligations import Bounds, deadlines, feasible, guard, ranks, schedule
from src.read import LENGTH
from src.suggestions import complete, score

from .common import Trial, bootstrap, write
from .suggestions import BASE

FILE = OUT / "protected_views.json"
K = (1, 3, 5, 8)
THRESHOLDS = np.unique(np.r_[0.0, np.geomspace(1.0e-6, 1.0, 25)])


def priority(b, y, known, strength=0.75, fallback=-1.25):
    return b + strength * np.where(known, y, fallback)


def online(prior, verify, threshold, late=3, settings=BASE):
    """Supply only one verifier payload per active row. No unseen value enters the result."""
    b = np.asarray(prior, "d")
    n, m = b.shape
    if not (np.isfinite(b).all() and (np.diff(b, axis=1) <= 0).all() and m == 8):
        raise ValueError("Check shortlist")
    obs = np.zeros((n, m, 8), "f")
    used = np.zeros(n, int)
    y = np.zeros_like(b)
    ranking = np.full((n, m), -1, int)
    columns = np.arange(m)
    rows = np.arange(n)
    for k in range(m):
        if not len(rows):
            break
        obs[rows, k] = verify(rows, k)
        y[rows, k] = score(obs[rows, k], settings)
        known = columns <= k
        high = b[rows] + y[rows]
        ready = (
            (high[:, : k + 1].max(1) >= b[rows, k + 1]) if k + 1 < m else np.ones(len(rows), bool)
        )
        q = rows[ready]
        if len(q):
            h = high[ready]
            low = h - settings["limit"] * (~known)
            values = priority(b[q], y[q], known)
            ok, order = guard(low, h, values, columns >= late, K, threshold)
            used[q[ok]] = k + 1
            ranking[q[ok]] = order[ok]
        rows = rows[used[rows] == 0]
    assert (used > 0).all() and (ranking[:, 0] < used).all()
    return ranking, used, obs[np.arange(n), ranking[:, 0]]


class Problem:
    def __init__(self, t):
        self.t = t
        self.b = t.p.astype("d")
        w, self.first, self.y = complete(self.b, t.o, BASE)
        self.full = np.argsort(-(self.b + self.y), axis=1, kind="stable")
        self.true = np.argsort(self.full, axis=1)
        self.length = t.o[:, :, LENGTH].cumsum(1)
        self.pos = np.arange(self.b.shape[1])
        self.regions = {}
        self.cnt = t.i
        self.groups = dict(
            all=np.ones(len(w), bool), miss=t.hit[t.i, w] == 0, late=t.hit[:, 3:].sum(1) > 0
        )
        self.target = self.cover(self.full)
        for k in range(1, len(self.pos) + 1):
            known = self.pos < k
            h = self.b + np.where(known, self.y, 0)
            low = h - BASE["limit"] * (~known)
            self.regions[k] = ranks(low, h)

    def cover(self, x):
        return np.take_along_axis(self.t.hit, x, axis=1).cumsum(1)

    def protect(self, threshold, late=3, minimum=1):
        m = len(self.pos)
        n = len(self.b)
        depth = np.zeros(n, int)
        required = np.empty((n, m), int)
        for k, info in self.regions.items():
            idx = np.flatnonzero((self.first <= k) & (depth == 0) & (minimum <= k))
            if not len(idx):
                continue
            bounds = Bounds(info.best[idx], info.worst[idx], info.ceiling[idx])
            due = deadlines(bounds, self.pos >= late, K, threshold)
            ok = feasible(due)
            required[idx[ok]] = due[ok]
            depth[idx[ok]] = k
        assert (depth > 0).all()
        answer = schedule(required, priority(self.b, self.y, self.pos < depth[:, None]))
        assert (answer[:, 0] == self.full[:, 0]).all()
        return answer, depth

    def audit(self, rule, x, n):
        seen = np.zeros_like(self.b)

        def verify(rows, k):
            seen[rows, k] += 1
            return self.t.o[rows, k]

        start = time.perf_counter_ns()
        z, d, span = online(self.b, verify, **rule)
        elapsed = (time.perf_counter_ns() - start) / 1000 / len(d)
        assert np.array_equal(z, x) and np.array_equal(n, d)
        assert np.array_equal(seen, self.pos[None, :] < n[:, None])
        assert np.array_equal(span, self.t.o[self.t.i, self.full[:, 0]])
        return elapsed

    def rows(self, tag, order, n, threshold=-1, late=8, us=0, detail=False):
        a = self.cover(order)
        ranked = np.argsort(order, axis=1)
        out = []
        for name, mask in self.groups.items():
            i = self.cnt[mask]
            data = dict(
                policy=tag,
                subset=name,
                threshold=threshold,
                late=late,
                n=len(i),
                reads=n[i].mean(),
                p95_reads=np.quantile(n[i], 0.95),
                tokens=self.length[i, n[i] - 1].mean(),
                extra=(n - self.first)[i].mean(),
                us_replay=us,
                f1=self.t.f1[i, order[i, 0]].mean(),
                hit1=a[i, 0].mean(),
            )
            for k in (3, 5):
                v = a[i, k - 1] - self.target[i, k - 1]
                lost = ((ranked[i] >= k) & (self.true[i] < k))[:, 3:]
                if late <= 3:
                    assert not lost.any()
                data.update(
                    {
                        f"hit{k}": a[i, k - 1].mean(),
                        f"delta{k}": v.mean(),
                        f"better{k}": int((v > 0).sum()),
                        f"worse{k}": int((v < 0).sum()),
                        f"lost_sites{k}": int(lost.sum()),
                    }
                )
                if detail:
                    _, lo, hi = bootstrap(v, self.t.cluster[i])
                    data.update({f"lo{k}": lo, f"hi{k}": hi, f"passes{k}": lo > -0.01})
            out.append(data)
        return out

    def scan(self):
        rows = []
        for late in (3, 8):
            for cut in THRESHOLDS:
                x, n = self.protect(cut, late)
                rows.extend(self.rows(f"guard{late}", x, n, cut, late))
        return rows


def select():
    x = Problem(Trial("check", 3072))
    rows = x.scan()
    write("protected_views_check", rows)
    rules = {}
    for late in (3, 8):
        for name, groups in (("primary", ("all", "miss")), ("overall", ("all",))):
            a = []
            for cut in THRESHOLDS:
                ready = [
                    r
                    for r in rows
                    if r["late"] == late and r["threshold"] == cut and r["subset"] in groups
                ]
                if all(min(z["delta3"], z["delta5"]) >= -0.0025 for z in ready):
                    a.append(ready[0])
            pick = min(a, key=lambda z: (z["reads"], z["threshold"]))
            rules[f"guard{late}_{name}"] = dict(threshold=pick["threshold"], late=late)
        rules[f"guard{late}_flexible"] = dict(threshold=1.0, late=late)
    rules["exact"] = dict(threshold=0.0, late=3)
    print(rules, flush=True)
    FILE.write_text(json.dumps(rules, indent=2) + "\n")


def evaluate(part):
    x = Problem(Trial(part))
    trace = x.scan()
    write(f"protected_views_{part}_curve", trace)
    rows = []
    for tag, policy in json.loads(FILE.read_bytes()).items():
        order, depth = x.protect(**policy)
        us = x.audit(policy, order, depth)
        data = x.rows(tag, order, depth, **policy, us=us, detail=True)
        rows.extend(data)
        print(
            part,
            tag,
            *(round(data[0][q], 5) for q in ("reads", "tokens", "hit3", "hit5")),
            *(round(data[-1][q], 5) for q in ("delta3", "delta5")),
            flush=True,
        )
    for k in (1, 2, 3, 4, 5, 6, 7, 8):
        # Reference policy with the same first-answer stopping rule and a fixed minimum prefix.
        depth = np.maximum(x.first, k)
        value = priority(x.b, x.y, x.pos < depth[:, None])
        if k == 8:
            value = x.b + x.y
        value[x.cnt, x.full[:, 0]] = np.inf
        order = np.argsort(-value, axis=1, kind="stable")
        rows.extend(x.rows(f"at_least_{k}", order, depth, detail=True))
    write(f"protected_views_{part}", rows)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "select":
            select()
        else:
            evaluate(job)
