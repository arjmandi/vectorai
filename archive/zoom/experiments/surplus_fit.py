"""Estimate the last-call break-even price and feasible plans at the first response."""

import argparse
from time import perf_counter

import numpy as np
from catboost import CatBoostRegressor

from src.edge_data import digest
from src.surplus import OPTIONS, PRICES, RULES, gains, lines, ratio, tune
from src.vertex_study import verify

from .common import write
from .damage_inputs import records
from .jury_choose import observed, sequence
from .jury_fit import data_for, truth
from .jury_inputs import PANELS, indices
from .surplus_scores import HOME, arrays, fingerprint


def paths(panel):
    order = sequence(panel)
    if panel == "given":
        order = order[:, [0, 1, 3]]
    distinct, count = np.unique(order, axis=0, return_counts=True)
    if len(distinct) != (1 if panel == "found" else 12) or len(set(count)) != 1:
        raise ArithmeticError("Unexpected view paths")
    return distinct


def positions(panel):
    a = paths(panel)
    slot = {tuple(v): i for i, v in enumerate(indices(panel)[1].T)}
    return a, np.array([slot[tuple(p[:2])] for p in a])


def train(x, y, weight=None):
    if (
        x.ndim != 2
        or len(x) != len(y)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or y.ndim not in (1, 2)
    ):
        raise ValueError("Invalid training examples")
    learner = CatBoostRegressor(
        loss_function="MultiRMSE" if y.ndim == 2 else "RMSE",
        random_seed=674381,
        iterations=96,
        depth=4,
        learning_rate=0.065,
        l2_leaf_reg=6.0,
        border_count=48,
        bootstrap_type="No",
        thread_count=1,
        allow_writing_files=False,
        verbose=False,
    )
    learner.fit(x, y, sample_weight=weight)
    if learner.tree_count_ != 96:
        raise ArithmeticError("Missing trees")
    return learner


def predict(model, x):
    return model.predict(x, thread_count=1)


class Inputs:
    """Path expansion preserves question identity. Time never appears in the features."""

    def __init__(self, panel, data):
        self.panel = panel
        order, idx = positions(panel)
        self.order = order
        self.n = len(data["ids"])
        self.m = len(order)
        self.N = self.n * self.m
        self.book = data["ids"] // 100000
        self.single = data["single"][:, order[:, 0]].reshape(self.N, -1)
        self.both = data["pairs"][:, idx].reshape(self.N, -1)
        self.time = data["seconds"][:, order].reshape(self.N, 3)
        self.empty = data["empty"]
        self.observed = observed(panel, data)
        self.s = self.score(self.observed["single"])
        self.y = truth(panel, data["ids"])[:, order].reshape(self.N, 3)

    def score(self, raw):
        z = np.where(self.empty, 0, np.clip(raw, 0, 1))
        return z[:, self.order].reshape(self.N, 3)

    def start(self, s, i):
        return np.column_stack([self.single[i], s[i, 0]]).astype("f")

    def visited(self, s, i):
        a, b = s[i, 0], s[i, 1]
        return np.column_stack([self.both[i], a, b, b - a, abs(b - a), np.maximum(a, b)]).astype(
            "f"
        )

    def final(self, s, target, train_rows, test_rows, extra=False):
        if np.any(train_rows & test_rows) or not train_rows.any() or not test_rows.any():
            raise ValueError("Overlapping or empty threshold split")
        z = target[:, 2]
        sec = self.time[train_rows, 2]
        x = self.visited(s, train_rows)
        q = self.visited(s, test_rows)
        y = z / sec
        model = train(x, y, sec / sec.mean())
        weighted = np.clip(predict(model, q), -1, 1)
        if not extra:
            return weighted
        raw = np.clip(predict(train(x, y), q), -1, 1)
        movement = predict(train(x, z), q)
        cost = predict(train(x, sec), q)
        common = ratio(z.mean(), sec.mean())
        return np.column_stack([weighted, raw, ratio(movement, cost), np.full(len(q), common)])

    def fit(self, work, inner, nested):
        group = np.repeat(inner, self.m)
        held = group < 0
        if not np.array_equal(held, np.repeat(self.book == work, self.m)):
            raise ValueError("Work leaked")
        s = self.score(nested[0])
        held_scores = np.where(held[:, None], self.s, s)
        h = np.full(self.N, np.nan)
        for k in range(6):
            sub = (group >= 0) & (group != k)
            test = group == k
            mix = np.where(test[:, None], s, self.score(nested[k + 1]))
            delta = gains(mix[sub], self.y[sub])
            h[test] = self.final(mix, delta, sub, test)
        delta = gains(s[~held], self.y[~held])
        threshold = self.final(held_scores, delta, ~held, held, True)
        proposals = lines(delta, self.time[~held], h[~held])
        menus = np.array([tune(s[~held, 0], proposals, p) for p in PRICES])
        # Do not train the known zero pair. Share all other conditional changes and fees.
        target = proposals[:, 1:] * np.array([1.0, 0.01])
        model = train(self.start(s, ~held), target.reshape(len(target), -1))
        y = predict(model, self.start(held_scores, held)).reshape(held.sum(), OPTIONS - 1, 2)
        first = np.zeros((held.sum(), OPTIONS, 2))
        first[:, 1:, 0] = np.clip(y[:, :, 0], -1, 1)
        first[:, 1:, 1] = np.maximum(y[:, :, 1] * 100.0, 0.1)
        return held, first, threshold, menus, h[~held]


def estimates(panel, pilot):
    verify("SURPLUS-FIT-CODE.sha256")
    verify("SURPLUS-NESTED-" + panel.upper() + ".sha256")
    # Each outer fold checks its own rows in the same one-pass CSV reader.
    check = tuple(records("surplus_nested_" + panel))
    data = data_for(panel)
    d = Inputs(panel, data)
    threshold = np.full((d.N, len(RULES)), np.nan)
    first = np.full((d.N, OPTIONS, 2), np.nan)
    controls = np.full((d.N, len(PRICES), 2), np.nan)
    stats = []
    for work, inner in arrays(d.book):
        t = perf_counter()
        nested = np.load(HOME / f"{panel}-{work}.npy")
        expected = {r["archive"] for r in check if int(r["work"]) == work}
        if expected != {fingerprint(nested)}:
            raise ValueError("Changed nested scores")
        held, value, h, menus, out = d.fit(work, inner, nested)
        if np.isfinite(first[held]).any():
            raise ArithmeticError("Repeated test work")
        first[held], threshold[held], controls[held] = value, h, menus
        record = dict(
            work=work,
            inner=int((~held).sum()),
            outer=int(held.sum()),
            paths=d.m,
            open_features=d.single.shape[1] + 1,
            both_features=d.both.shape[1] + 5,
            seconds=perf_counter() - t,
            oof=fingerprint(out),
            last=fingerprint(h),
            lines=fingerprint(value),
            controls=fingerprint(menus),
        )
        if not np.isfinite(value).all() or not np.isfinite(h).all():
            raise ArithmeticError("Missing forecast")
        stats.append(record)
        print(panel, work, int(held.sum()), round(record["seconds"], 3), flush=True)
        if pilot:
            return
    if not all(np.isfinite(v).all() for v in (threshold, first, controls)):
        raise ArithmeticError("Incomplete prediction")
    file = HOME / f"{panel}-policy.npz"
    np.savez(
        file, ids=data["ids"], order=d.order, forecast=threshold, lines=first, controls=controls
    )
    checksum = digest(file)
    write("surplus_fit_" + panel, [dict(**r, archive=checksum) for r in stats])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panel", choices=PANELS)
    p.add_argument("--pilot", action="store_true")
    x = p.parse_args()
    estimates(x.panel, x.pilot)
