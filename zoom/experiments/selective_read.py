"""Select the value of a full read after a cheap preview. Train, select and evaluate separately."""

import json
import sys
import time

import numpy as np
from catboost import CatBoostRegressor

from src.data import OUT
from src.selective import (
    ACTIONS,
    policy,
    prepare,
    proposed,
    spending,
    take,
    targets,
    vectorized,
    verify,
)

from .aperture_eval import HOME
from .challenge import Panel
from .common import write
from .slim_eval import CANDIDATES, file, small
from .slim_setup import HOME as MODELS

ROOT = MODELS / "policies"
SETTINGS = json.loads((OUT / "bounded.json").read_bytes())
METRICS = (
    "em",
    "f1",
    "hit",
    "grounded",
    "big",
    "tokens",
    "small",
    "small_tokens",
    "preview",
    "price",
)
FAMILY = ("adaptive", "static", "direct", "certificate", "one", "one_rule")
COST = (
    0.0,
    0.001,
    0.002,
    0.003,
    0.004,
    0.005,
    0.006,
    0.008,
    0.01,
    0.012,
    0.015,
    0.018,
    0.02,
    0.025,
    0.03,
    0.035,
    0.04,
    0.05,
    0.06,
    0.07,
    0.08,
    0.09,
    0.10,
    0.12,
    0.15,
    0.2,
    0.3,
    0.5,
    1.0,
)
TOL = (0.0, 0.005, 0.01, 0.015)
CUTS = (
    -0.003,
    -0.01,
    -0.02,
    -0.03,
    -0.05,
    -0.08,
    -0.10,
    -0.15,
    -0.2,
    -0.25,
    -0.3,
    -0.4,
    -0.5,
    -0.6,
    -0.75,
    -1.0,
    -1.25,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -7.0,
    -10.0,
)


def formula(tag):
    return ROOT / (tag + ".cbm")


def schedule(model):
    if model == "pointer":
        yield "pointer", dict(model=model, gain=2.0, k=0)
        return
    for name, cfg in json.loads(file(model).read_bytes()).items():
        if cfg["k"] <= 2:
            yield model + "_" + name, dict(model=model, **cfg)


def relative(model):
    if model == "pointer":
        return 0.0
    net = json.loads((MODELS / model / "net.json").read_bytes())

    # Transformer forward work proxy for 175 visible tokens. Same for every policy.
    def units(d):
        return d * (12 * d + 2 * 175)

    return units(net["hidden_size"]) * net["num_hidden_layers"] / (units(384) * 12)


def direct_cost(large, token):
    return spending(token, large)


class Paths:
    def __init__(self, panel, cfg, readouts):
        t = panel.t
        self.t = t
        self.cfg = cfg
        k = cfg["k"]
        self.head = bool(k == 0 or cfg["gain"])
        head = panel.pointers if self.head else None
        order, b = proposed(t.p, head, cfg["gain"])
        if k:
            raw, small_merit, cost, query = readouts
            small_raw = take(raw, order[:, :k])
        else:
            with np.load(HOME / f"{t.split}_query.npz") as f:
                query = np.diff(f["ptr"])[t.rows]
            cost = t.o[:, :, 6]
            small_raw = None
            small_merit = panel.answers
        self.token = take(cost, order)
        idx, self.b, preview, self.conf, self.x = prepare(
            t.p, head, cost, query, cfg, small_raw, (order, b)
        )
        assert np.array_equal(order, idx)
        self.big = take(t.o[:, :, 2:4], order)
        self.loc, self.reads = vectorized(self.b, self.big, SETTINGS)
        ids = take(order, self.loc)
        self.y = np.stack([take(z, ids) for z in (t.em, t.f1, t.hit, t.support)], axis=-1)
        self.y[:, 0] = small_merit[t.i, order[t.i, preview]]
        self.size = take(np.column_stack([np.zeros(len(t.i)), self.token.cumsum(1)]), self.reads)
        self.v = direct_cost(self.reads, self.size)
        self.preview = preview
        self.cost = self.token[:, :k].sum(1)
        self.baseline = panel.base["fixed8"][0]
        self.premium = spending(self.cost, k) * relative(cfg["model"])
        # A transparent surcharge on the token head. A real timing check must follow.
        if self.head:
            self.premium += 0.08

    def train(self, tag):
        start = time.perf_counter()
        y = targets(self.y, self.v)
        net = CatBoostRegressor(
            loss_function="MultiRMSE",
            iterations=140,
            depth=5,
            learning_rate=0.075,
            l2_leaf_reg=6.0,
            random_seed=1721,
            thread_count=2,
            verbose=False,
            allow_writing_files=False,
            border_count=64,
        )
        net.fit(self.x, y)
        net.save_model(str(formula(tag)))
        return dict(
            tag=tag,
            n=len(y),
            features=self.x.shape[1],
            seconds=time.perf_counter() - start,
            bytes=formula(tag).stat().st_size,
            ratio=relative(self.cfg["model"]),
        )

    def predict(self, tag):
        model = CatBoostRegressor().load_model(str(formula(tag)))
        self.predicted = model.predict(self.x, thread_count=1)

    def actions(self, cfg):
        kind = cfg["kind"]
        if kind == "rule":
            return np.full(len(self.conf), cfg["rule"], int)
        if kind == "confidence":
            return np.where(self.conf < cfg["cut"], cfg["rule"], 0)
        return policy(self.predicted, self.token, cfg["price"], kind)

    def outcomes(self, a, check=False):
        if check:

            def probe(i, k):
                return self.big[i, k]

            loc, count = verify(self.b, a, SETTINGS, probe)
            assert np.array_equal(count, self.reads[self.t.i, a])
            assert np.array_equal(loc, self.loc[self.t.i, a])
        i = self.t.i
        k = self.cfg["k"]
        return np.column_stack(
            [
                self.y[i, a],
                self.reads[i, a],
                self.size[i, a],
                np.full(len(a), k),
                self.cost,
                a == 0,
                self.v[i, a] + self.premium,
            ]
        )

    def metrics(self, a):
        i = self.t.i
        return np.r_[
            self.y[i, a].mean(0),
            self.reads[i, a].mean(),
            self.size[i, a].mean(),
            self.cfg["k"],
            self.cost.mean(),
            (a == 0).mean(),
            (self.v[i, a] + self.premium).mean(),
        ]

    def options(self):
        for j in range(len(ACTIONS)):
            yield dict(kind="rule", rule=j)
        for j in (1, 2, 3, 5, 6, 7, 8, 9):
            for cut in CUTS:
                yield dict(kind="confidence", rule=j, cut=cut)
        for kind in FAMILY:
            for price in COST:
                yield dict(kind=kind, price=price)


def choice(tag):
    return ROOT / (tag + ".json")


def pick(paths, tag):
    paths.predict(tag)
    ref = paths.baseline.mean(0)
    records = []
    configs = []
    for cfg in paths.options():
        a = paths.actions(cfg)
        point = paths.metrics(a)
        margin = min(point[1] - ref[1], point[2] - ref[2])
        records.append(
            dict(
                tag=tag,
                kind=cfg["kind"],
                rule=cfg.get("rule", -1),
                cut=cfg.get("cut", 0.0),
                weight=cfg.get("price", 0.0),
                **dict(zip(METRICS, point, strict=True)),
                gap=margin,
            )
        )
        configs.append(cfg)
    chosen = {}
    for mode in ("rule", "confidence", *FAMILY):
        valid = [j for j, z in enumerate(records) if z["kind"] == mode]
        for eps in TOL:
            keep = [j for j in valid if records[j]["gap"] >= -eps]
            active = keep or valid
            j = (
                min(active, key=lambda i: (records[i]["price"], -records[i]["gap"]))
                if keep
                else max(active, key=lambda i: records[i]["gap"])
            )
            chosen[f"{mode}_{eps:g}"] = dict(
                main=paths.cfg,
                decision=configs[j],
                validation=records[j],
                qualified=bool(keep),
                tolerance=eps,
            )
    choice(tag).write_text(json.dumps(chosen, indent=2, sort_keys=True) + "\n")
    return records


def fit(models):
    ROOT.mkdir(exist_ok=True)
    tagname = "all" if models == ["pointer", *CANDIDATES] else "_".join(models)
    for split in ("tune", "check"):
        panel = Panel(split, "main")
        report = []
        for model in models:
            readouts = None if model == "pointer" else small(panel, model)
            for tag, cfg in schedule(model):
                paths = Paths(panel, cfg, readouts)
                if split == "tune":
                    report.append(paths.train(tag))
                    print(report[-1], flush=True)
                else:
                    table = pick(paths, tag)
                    report.extend(table)
                    z = json.loads(choice(tag).read_bytes())["adaptive_0.01"]
                    print(split, tag, z["validation"]["price"], z["validation"]["gap"], flush=True)
        write(f"selective_{tagname}_{split}", report)


if __name__ == "__main__":
    fit(sys.argv[1:] or ["pointer", *CANDIDATES])
