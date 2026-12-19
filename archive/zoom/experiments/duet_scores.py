"""Calibrate two independent reader prices and matched simpler alternatives."""

import argparse
import csv
import json
import time
from itertools import product

import numpy as np
from scipy.stats import qmc

from src.data import CACHE, OUT, RESULTS
from src.duet import Rule, complete, minimum, resolve

from .beam_policy import Data
from .common import write

PRICE = 0.08
FLOORS = {"buffer": 0.0025, "strict": 0.0, "near": -0.0025, "half": -0.005, "point": -0.01}
LARGE = {"joint", "cheap", "direct", "joint_reverse", "both"}


class Panel(Data):
    def __init__(self, split):
        super().__init__(split)
        with np.load(CACHE / f"joint-pair-{split}.npz") as f:
            self.tiny = np.diff(f["offsets"]).reshape(len(self.i), 4)
            self.tiny *= np.arange(4)[None, :] < self.width[:, None]
        with open(RESULTS / f"hot_{split}_ids.csv") as f:
            self.fold = np.array([int(r["qhash"][:12], 16) % 5 for r in csv.DictReader(f)])
        assert np.array_equal(self.eligible, self.width > 1)
        self.rules = json.loads((OUT / "beam_rule.json").read_text())

    def duet(self, cfg, audit=False, expensive_first=False):
        rule = Rule(**cfg)
        v = resolve(
            self.prior,
            self.width,
            lambda i, j: self.small[i, j],
            lambda i, j, d: self.obs[i, j, d],
            rule,
            expensive_first,
        )
        micros = v.small & self.eligible[:, None]
        macro = v.big & self.eligible[:, None, None]
        work = self.combine(v.selected, v.selected == 4, macro, micros.sum(1), base=rule.base)
        small_tokens = (micros * self.tiny).sum(1)
        diagnostics = {}
        if audit:
            exact = complete(self.prior, self.width, self.small, self.obs, rule)
            assert np.array_equal(exact, v.selected)
            lower = minimum(
                self.prior, self.width, self.small, self.obs, self.tiny * PRICE, self.bytes, rule
            )
            actual = small_tokens * PRICE + (macro * self.bytes).sum((1, 2))
            assert np.all(lower[self.eligible] <= actual[self.eligible] + 1.0e-6)
            diagnostics = {
                "minimum": lower * self.eligible,
                "verification": actual,
                "rounds": v.rounds * self.eligible,
                "different": (exact != v.selected).astype(int),
            }
        return work, small_tokens, diagnostics

    def execute(self, family, cfg, audit=False):
        if family in LARGE:
            return self.duet(cfg, audit, family == "joint_reverse")
        elif family == "base":
            work = self.model(cfg["name"])
        elif family == "fixed":
            work = self.fixed(**cfg)
        elif family == "agreement":
            cut = cfg["cut"]
            gate = cfg["limit"]
            limit = cfg["threshold"]
            valid = self.eligible
            serve = (self.prior[:, 0] - self.prior[:, 1] < gate) & valid
            rank = np.argsort(-self.pair, axis=1, kind="stable")
            margin = self.pair[self.i, rank[:, 0]] - self.pair[self.i, rank[:, 1]]
            ask = serve & (margin < np.where(rank[:, 0] != 0, limit, cut))
            work = self.combine(
                np.where(serve, rank[:, 0], 0), ask, small=self.width * serve, base=cfg["base"]
            )
        else:
            work = self.simple(**cfg)
        return work, (work.small > 0) * self.tiny.sum(1), {}

    def score(self, family, cfg, audit=False):
        work, tiny, diagnostics = self.execute(family, cfg, audit)
        hits = self.compare(work.ids)
        cost = work.tokens + tiny * PRICE
        return dict(
            ids=work.ids,
            em=hits == 2,
            recall=hits / 2,
            price=cost,
            large=work.tokens,
            small=tiny,
            calls=work.inputs,
            checks=work.small,
            fallback=work.delegated,
            zero=work.inputs == 0,
            changed=(np.sort(work.ids, axis=1) != np.sort(self.beam2, axis=1)).any(1),
            **diagnostics,
        )


def grid():
    for method in ["top2", "beam1", "beam2"]:
        yield "base", dict(name=method)
    for k, d, w in product([1, 2, 3, 4], [True, False], [0.0, 0.25, 0.5, 1.0]):
        yield "fixed", dict(k=k, both=d, weight=w)
    for base, cut in product(
        ["beam1", "beam2"],
        [0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 16.0, 1000.0],
    ):
        yield "gap", dict(kind="gap", cut=cut, base=base)
        for limit in [3.0, 5.0, 7.0, 10.0, 1000.0]:
            yield "small", dict(kind="small", cut=cut, limit=limit, base=base)
            for threshold in [7.0, 13.0, 1000.0]:
                yield "agreement", dict(cut=cut, limit=limit, threshold=threshold, base=base)
        for kind, threshold in product(
            ["first", "reverse"], [-3.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        ):
            yield "lead", dict(kind=kind, cut=cut, limit=threshold, base=base)
    # Same low-discrepancy designs for independent components. The single-reader
    # candidates therefore include the corresponding ablations of every joint score.
    options = [
        [2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0],
        [8.0, 10.0, 12.0, 14.0, 16.0, 18.0],
        [0.5, 1.0, 1.5, 2.0],
        [3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0],
        [-1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        [0.5, 1.0, 1.5, 2.0, 3.0, 4.0],
        [-14.0, -10.0, -9.0, -8.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0],
        ["beam1", "beam2"],
    ]
    seen = set()
    for point in qmc.Sobol(len(options), scramble=True, seed=7017).random_base2(10):
        params = [x[int(len(x) * u)] for x, u in zip(options, point, strict=True)]
        for family in ["joint", "both", "cheap", "direct"]:
            a, b, c, d, e, f, y, ref = params
            if family == "direct":
                a = b = 0.0
                c = 1.0
            elif family == "cheap":
                d = e = 0.0
                f = 1.0
            config = dict(
                small_cap=a,
                small_target=b,
                small_slope=c,
                big_cap=d,
                big_target=e,
                big_slope=f,
                outside=y,
                directions=2 if family == "both" else 1,
                base=ref,
            )
            key = family, *config.values()
            if key not in seen:
                yield family, config
                seen.add(key)


def select(split, configs=None, name="duet"):
    data = Panel(split)
    held = split == "test"
    f = data.fold if held else np.zeros(len(data.i), "i")
    n = 5 if held else 1
    counts = np.bincount(f, minlength=n)
    hit = []
    price = []
    opts = list(grid()) if configs is None else list(configs)
    tick = time.perf_counter()
    for a, (family, cfg) in enumerate(opts):
        z = data.score(family, cfg)
        hit.append(np.bincount(f, weights=z["em"], minlength=n))
        price.append(np.bincount(f, weights=z["price"], minlength=n))
        if (a + 1) % 256 == 0:
            print(split, a + 1, len(opts), round(time.perf_counter() - tick, 2), flush=True)
    beam = opts.index(("base", dict(name="beam2")))
    groups = np.array([family for family, _ in opts])
    hit = np.array(hit)
    price = np.array(price)
    selected = []
    details = []
    for j in range(n):
        used = (np.arange(n) != j) if held else np.ones(n, bool)
        h = hit[:, used].sum(1)
        size = counts[used].sum()
        cost = price[:, used].sum(1) / size
        picks = {}
        families = sorted(set(groups) - {"base"})
        for group, delta in product(families, FLOORS):
            target = h[beam] + size * FLOORS[delta]
            eligible = np.flatnonzero((groups == group) & (h >= target - 1.0e-8))
            pick = min(eligible, key=lambda v: (cost[v], -h[v], v)) if len(eligible) else beam
            key = f"{group}_{delta}"
            policy, cfg = opts[pick]
            picks[key] = dict(family=policy, config=cfg)
            details.append(
                dict(
                    fold=j,
                    key=key,
                    available=len(eligible),
                    choice=policy,
                    cases=size,
                    correct=h[pick],
                    beam=h[beam],
                    em=h[pick] / size,
                    price=cost[pick],
                    options=json.dumps(cfg, sort_keys=True),
                )
            )
        selected.append(picks)
    stem = name + ("_held" if held else "_train")
    (OUT / f"{stem}.json").write_text(json.dumps(selected, indent=2) + "\n")
    write(stem + "_selection", details)
    print(split, "done", time.perf_counter() - tick, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("splits", nargs="+", choices=["tune", "test"])
    a = p.parse_args()
    for part in a.splits:
        select(part)
