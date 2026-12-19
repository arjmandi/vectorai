"""Frozen comparisons A and B. Query scores and address-level records stay in the local cache."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.nano_order import NAMES
from src.peer_spend import paths, serve
from src.review_discount import Forecast, features, labels, spend

from .common import write
from .forum_bids import RATIOS, apply, choice, datasets, model, split
from .forum_cases import Grade, Input, blocks, controls
from .forum_index import DEV, TEST, path
from .forum_index import NAMES as TASKS
from .nano_data import DOMAINS
from .nano_purchase import ACTIONS, Panel, fixed, joined
from .peer_choose import POINTS, address, chosen

TAG_A = "forum_a"
TITLES = ("full", "title")


def store(name, tag):
    return path(name, "reply", tag)


def metrics(table):
    return dict(zip(NAMES, table.mean(0), strict=True))


class Ledger:
    def __init__(self, x, g, tag):
        self.x = x
        self.g = g
        self.tag = tag
        self.fixed = []
        self.schedule = []
        self.values = []
        self.prices = []
        self.counts = []
        self.rows = []
        self.checks = []
        self.extra = {}

    def baseline(self, keys, scores, fee, calls):
        if self.fixed or self.schedule:
            raise ValueError("Fixed policies must come first")
        self.fixed = list(keys)
        self.values.append(scores)
        self.prices.append(fee)
        self.counts.append(np.broadcast_to(calls, fee.shape))

    def put(self, desc, q, value, paid, calls, extra=None):
        key = desc + "|" + f"{q:g}"
        self.schedule.append(key)
        self.values.append(value[:, None, :])
        self.prices.append(paid[:, None])
        self.counts.append(calls[:, None])
        if extra is not None:
            self.extra[key] = extra
        return key

    def close(self, save=True):
        keys = self.fixed + self.schedule
        v, w, c = [np.concatenate(a, axis=1) for a in (self.values, self.prices, self.counts)]
        assert v.shape == (*w.shape, len(NAMES)) and c.shape == w.shape == (
            len(self.x.ids),
            len(keys),
        )
        assert np.isfinite(v).all() and (v >= 0).all() and (v <= 1.0000001).all()
        assert len(set(keys)) == len(keys) and (c >= 0).all() and (w >= 0).all()
        if save:
            np.savez_compressed(
                store(self.x.name, self.tag),
                metrics=v,
                fees=w,
                calls=c,
                keys=keys,
                nfixed=len(self.fixed),
                late=self.g.late,
                missing=self.g.recall == 0,
                **self.extra,
            )
        for group, mask in [
            ("all", np.ones(len(v), bool)),
            ("late", self.g.late),
            ("missing", self.g.recall == 0),
        ]:
            if not mask.any():
                continue
            for i, k in enumerate(keys):
                self.rows.append(
                    dict(
                        task=self.x.name,
                        method=k,
                        subset=group,
                        fixed=i < len(self.fixed),
                        n=mask.sum(),
                        calls=c[mask, i].mean(),
                        tokens=w[mask, i].mean(),
                        **metrics(v[mask, i]),
                    )
                )
        return self


def forecast():
    a = joined([Panel.read(k, "static") for k in DOMAINS])
    return Forecast.fit(a.x, labels(a.y, a.count), a.z)


def peer(x, g, net, save=True):
    lag = Ledger(x, g, TAG_A)
    rules = chosen()
    n = len(x.ids)
    z = x.full
    raw = g.evaluate(fixed(x.ids, z))
    fees = np.column_stack([np.zeros(n, "i"), x.bcost.cumsum(1)])
    p = net.prior(features(x.positions))
    prior = p[:, :-1].max(1)
    post = g.evaluate(net.all_ranks(p, x.ids, z))
    lag.baseline(
        [f"{method}_{k}" for method in ("full", "post") for k in range(33)],
        np.column_stack([raw, post]),
        np.column_stack([fees, fees]),
        np.tile(np.arange(33), 2),
    )
    utility = net.plan(p, z[:, :4], ACTIONS)
    idx = np.arange(n)

    for cap in POINTS:
        purchase = np.zeros(n, "i")
        for sl in blocks(n):
            purchase[sl] = spend(utility[sl], ACTIONS, cap)
            assert purchase[sl].sum() <= cap * (sl.stop - sl.start)
        for mode, score in (("law", raw), ("posterior", post)):
            lag.put(mode, cap, score[idx, purchase], fees[idx, purchase], purchase)
        for name, rule in rules.items():
            w = np.empty(n, "i")
            permuted = np.empty((n, len(NAMES)))
            for sl in blocks(n):
                b = z[sl]
                rank = prior[sl]
                size = len(b)

                def read(i, j, local=b):
                    return local[i, j]

                paid, observed, trace = serve(size, 32, cap, rule, read, rank, True)
                ref = address(b, rule, paths(b, rule, rank), cap)
                np.testing.assert_array_equal(paid, ref)
                np.testing.assert_array_equal(np.isfinite(observed), np.arange(32) < paid[:, None])
                w[sl] = paid
                prob = np.bincount(paid, minlength=33) / size
                permuted[sl] = np.einsum("w,nwd->nd", prob, raw[sl])
                lag.checks.append(
                    dict(
                        task=x.name,
                        method=name,
                        cap=cap,
                        start=sl.start,
                        n=size,
                        rounds=len(trace),
                        single=1 + (paid.sum() - rule.start * size) // rule.step,
                        peak=max(trace),
                        min_width=paid.min(),
                        max_width=paid.max(),
                        bill=paid.sum(),
                        slack=cap * size - paid.sum(),
                        changed=(paid != cap).sum(),
                        tokens=fees[idx[sl], paid].sum(),
                    )
                )
            lag.put(name, cap, raw[idx, w], fees[idx, w], w)
            if name in ("adaptive", "one"):
                lag.put(name + "_permuted", cap, permuted, fees[idx, w], w)
                # Permuting the widths preserves the exact number of reviews but not necessarily tokens.
                # Charge expected tokens and expected pair counts for a random assignment.
                expected = np.zeros(n, "d")
                count = np.zeros(n, "d")
                for sl in blocks(n):
                    q = np.bincount(w[sl], minlength=33) / len(w[sl])
                    expected[sl] = fees[sl] @ q
                    count[sl] = w[sl].mean()
                lag.prices[-1] = expected[:, None]
                lag.counts[-1] = count[:, None]
                assert np.isclose(count.sum(), w.sum())
    return lag.close(save)


def second(x, g, m, roles, save=True):
    lag = Ledger(x, g, "forum_b_" + x.proposal)
    lag.baseline(*controls(x, g))
    options = sorted({split(k) for k in roles.values()})
    out, times = apply(x, g, m, options, RATIOS)
    lag.timing = times
    for role, config in roles.items():
        name, d = split(config)
        for q in RATIOS:
            a = out[name, d, q]
            lag.put(
                role,
                q,
                a.value,
                a.paid,
                a.first + a.second,
                np.column_stack([a.first, a.second, a.chosen]),
            )
            for sl, budget in zip(blocks(len(x.ids)), x.fees(q), strict=True):
                used = a.paid[sl].sum()
                assert used <= budget
                lag.checks.append(
                    dict(
                        task=x.name,
                        role=role,
                        method=config,
                        ratio=q,
                        start=sl.start,
                        n=sl.stop - sl.start,
                        opener=d,
                        min_title=a.first[sl].min(),
                        max_title=a.first[sl].max(),
                        title=a.first[sl].sum(),
                        body=a.second[sl].sum(),
                        reopen=(a.second[sl] > 0).sum(),
                        budget=budget,
                        tokens=used,
                        slack=budget - used,
                    )
                )
    return lag.close(save)


def run(view, smoke=False):
    if view == "a":
        fit = forecast()
        names = TASKS
        tag = TAG_A
        proposal = "full"
    else:
        if view not in TITLES:
            raise ValueError("Unknown study")
        proposal = view
        roles = json.loads(choice(view).read_bytes())
        fit = model(datasets(view))
        names = TEST
        tag = "forum_b_" + view
    rows = []
    checks = []
    times = []
    for name in DEV[:1] if smoke else names:
        start = clock()
        x = Input.read(name, proposal)
        g = Grade.read(x, release_test=not smoke)
        result = peer(x, g, fit, not smoke) if view == "a" else second(x, g, fit, roles, not smoke)
        rows.extend(result.rows)
        checks.extend(result.checks)
        times.extend(getattr(result, "timing", []))
        print(
            tag,
            name,
            len(x.ids),
            len(result.fixed),
            len(result.schedule),
            len(checks),
            round(clock() - start, 2),
            flush=True,
        )
        if not smoke:
            write(tag + "_tasks", rows)
            write(tag + "_queues", checks)
            if times:
                write(tag + "_inference", times)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        run(job.split("_")[-1], job.startswith("smoke_"))
