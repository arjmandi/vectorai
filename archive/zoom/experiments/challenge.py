"""Compete cheap and fully verified answers under a common exact scoring rule."""

import argparse
import json
from dataclasses import asdict
from itertools import product

import numpy as np
import pandas as pd

from src.competition import Competition, lazy, replay
from src.data import OUT, RESULTS

from .aperture_eval import HOME, Data
from .common import bootstrap, write
from .pointer_eval import response
from .reorder import Records

LABELS = ["em", "f1", "hit", "grounded", "reads", "tokens", "pointer", "free"]
WEIGHTS = [0.0, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]


def utility(t, w, raw, y, cheap, n, tokens):
    full = np.column_stack([a[t.i, w] for a in [t.em, t.f1, t.hit, t.support]])
    values = np.where(cheap[:, None], y[t.i, w], full)
    return np.column_stack([values, n, tokens, cheap, n == 0])


class Panel(Records):
    def __init__(self, split, tag):
        super().__init__(split, tag)
        self.split, self.tag = split, tag
        t = self.t
        with np.load(HOME / f"{split}_{tag}_anchors.npz") as f:
            assert np.array_equal(f["ids"][t.rows], t.ids)
            x = f["raw"][t.rows]
        self.evidence = self.raw.copy()
        self.confidence = x[:, :, 3]
        self.pointers = x
        self.answers = response(Data(split, tag), t.data, x, t.rows)
        self.orders = {}

    def ordered(self, upper):
        order = np.argsort(-upper, axis=1, kind="stable")
        size = np.take_along_axis(self.t.o[:, :, 6], order, axis=1).cumsum(1)
        return order, np.column_stack([np.zeros(len(order)), size])

    def verify(self, cfg, audit=False):
        t = self.t
        c = Competition(**cfg)
        b, k = c.proposals(t.p, self.evidence, self.confidence)
        loss = c.loss(t.o[:, :, 2], t.o[:, :, 3])
        w, cheap, n = replay(b, k, loss)
        if c.gain not in self.orders:
            self.orders[c.gain] = self.ordered(b)
        order, charge = self.orders[c.gain]
        merits = utility(t, w, self.pointers, self.answers, cheap, n, charge[t.i, n])
        if audit:
            explicit = np.column_stack([k, np.take_along_axis(b + loss, order, axis=1)])
            idx = explicit.argmax(1)
            assert np.array_equal(np.where(idx < 8, idx, order[t.i, idx - 8]), w)
            assert np.array_equal(idx < 8, cheap)
            best = explicit.max(1)
            bound = np.take_along_axis(b, order, axis=1)
            # Strictly larger upper limits and earlier equal-priority
            # verifier ties force a read. A full-reader winner is also read.
            required = (bound > best[:, None]) | (
                (bound == best[:, None]) & (np.arange(8)[None, :] <= idx[:, None] - 8)
            )
            assert np.array_equal(required.sum(1), n)
            for i in t.i:

                def measure(j, i=i):
                    return loss[i, j]

                assert lazy(b[i], k[i], measure) == (w[i], cheap[i], n[i])
        return merits, w

    def baseline(self):
        points = self.brief()
        out = {q: np.column_stack([v, v[:, 4] == 0]) for q, v in points.items()}
        out["only"] = np.column_stack([self.direct, self.direct[:, 4] == 0])
        cfg = json.loads((OUT / f"reorder_{self.tag}.json").read_text())
        for q, opt in cfg.items():
            value = self.evaluate(**opt)
            out[q] = np.column_stack([value, value[:, 4] == 0])
        return out

    def static(self):
        """Static number of large reads, with identical freedom of address, scoring and width."""
        t = self.t
        bounded = json.loads((OUT / "bounded.json").read_text())
        yield "pointer", np.column_stack([self.direct, self.direct[:, 4] == 0])
        col = np.arange(len(t.i))
        false = np.zeros(len(t.i), bool)
        for gain in WEIGHTS:
            b = t.p + gain * self.evidence
            order, price = self.ordered(b)
            for tag in ["direct", "two-1.35", "two-1.5", "two-1.7", "two-2.0", "two-2.5"]:
                if tag == "direct":
                    ell = 1.5 * (t.o[:, :, 2] - 0.5 * t.o[:, :, 3])
                else:
                    g = bounded[tag]
                    ell = Competition(
                        gain, 1.0, 0.0, g["scale"], g["center"], g["null"], g["limit"], 1.0
                    ).loss(t.o[:, :, 2], t.o[:, :, 3])
                value = np.take_along_axis(b + ell, order, axis=1)
                for k in range(1, 9):
                    if k == 1 and tag != "direct":
                        continue
                    w = order[col, value[:, :k].argmax(1)]
                    yield (
                        f"{tag}_{gain}_{k}",
                        utility(
                            t,
                            w,
                            self.pointers,
                            self.answers,
                            false,
                            np.full(len(col), k),
                            price[:, k],
                        ),
                    )


def grid():
    cfg = json.loads((OUT / "bounded.json").read_text())
    for gain, reliability, cut, scale, name in product(
        [0.75, 1.0, 1.5, 2.0, 3.0],
        [0.0, 0.5, 1.0],
        [0.0, 0.1, 0.18, 0.3, 0.5, 0.7, 1.0, 1.3],
        [2.0, 8.0, 32.0],
        ["two-1.35", "two-1.5", "two-1.7", "two-2.0", "two-2.5"],
    ):
        g = cfg[name]
        yield asdict(
            Competition(
                gain, reliability, cut, g["scale"], g["center"], g["null"], g["limit"], scale
            )
        )


def select(tag):
    panel = Panel("tune", tag)
    target = panel.base["fixed8"][0].mean(0)
    rows = []
    for cfg in grid():
        v, _ = panel.verify(cfg)
        mean = v.mean(0)
        gap = min(mean[1] - target[1], mean[2] - target[2])
        rows.append(dict(**cfg, **dict(zip(LABELS, mean, strict=True)), gap=gap))
    d = pd.DataFrame(rows)
    d["work"] = d.tokens + 20 * d.reads + 16 * (1 - d.free)
    plan = {}
    for mode, candidates in [
        ("joint", d),
        ("token", d[d.reliability == 0]),
        ("steep", d[d.slope == 32.0]),
    ]:
        for tol in (0.0, 0.003, 0.005, 0.01, 0.015):
            good = candidates[candidates.gap >= -tol]
            if not len(good):
                continue
            val = good.sort_values(["work", "gap"], ascending=[True, False]).iloc[0].to_dict()
            key = f"{mode}_{tol}"
            fields = {k: val[k] for k in next(grid())}
            plan[key] = fields
            print(
                key,
                fields,
                *[round(val[k], 4) for k in ["f1", "hit", "reads", "tokens", "free"]],
                flush=True,
            )
    (OUT / f"competition_{tag}.json").write_text(json.dumps(plan, indent=2) + "\n")
    write(f"competition_{tag}_grid", rows)


def check(split, tag):
    a = Panel(split, tag)
    policies = json.loads((OUT / f"competition_{tag}.json").read_text())
    cache = {}
    summary = []
    paired = []
    results = a.baseline()
    t = a.t
    late = t.hit[:, 4:].any(1)
    for k, cfg in policies.items():
        key = tuple(cfg.values())
        if key not in cache:
            cache[key] = a.verify(cfg, True)[0]
        results[k] = cache[key]
    for k, val in results.items():
        r = dict(
            method=k,
            n=len(t.i),
            **dict(zip(LABELS, val.mean(0), strict=True)),
            late_n=late.sum(),
            late_hit=val[late, 2].mean(),
            late_f1=val[late, 1].mean(),
            late_reads=val[late, 4].mean(),
            p95_depth=np.quantile(val[:, 4], 0.95),
            p95_tokens=np.quantile(val[:, 5], 0.95),
        )
        summary.append(r)
        if k not in policies:
            continue
        print(
            split,
            k,
            *[round(r[f], 5) for f in ["f1", "hit", "reads", "tokens", "free", "late_hit"]],
            flush=True,
        )
    for k in [v for v in results if v.startswith(("joint_", "mixed_", "prior_"))]:
        target = results[k]
        for ref in ["fixed8", "two-1.7", "direct_0.0", "direct_0.01", "mixed_0.01", "prior_0.0"]:
            if k == ref:
                continue
            for j in [1, 2, 3, 4, 5]:
                for group, idx in [("all", t.i), ("late", np.flatnonzero(late))]:
                    if group == "late" and j not in (1, 2):
                        continue
                    d, lo, hi = bootstrap(target[idx, j] - results[ref][idx, j], t.cluster[idx])
                    paired.append(
                        dict(
                            method=k,
                            baseline=ref,
                            group=group,
                            n=len(idx),
                            metric=LABELS[j],
                            delta=d,
                            lo=lo,
                            hi=hi,
                        )
                    )
    write(f"competition_{tag}_{split}", summary)
    write(f"competition_{tag}_{split}_diff", paired)
    np.savez_compressed(RESULTS / f"competition_{tag}_{split}.npz", rows=t.rows, **results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="main")
    p.add_argument("modes", nargs="+", choices=["select", "tune", "check", "test", "adv"])
    a = p.parse_args()
    for mode in a.modes:
        if mode == "select":
            select(a.tag)
        else:
            check(mode, a.tag)
