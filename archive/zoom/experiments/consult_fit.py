"""Fit which action to take and estimate the value of buying an intermediate observation."""

import json
import time
from itertools import product

import numpy as np
from catboost import CatBoostRegressor

from src.consult import DEPTHS, RATES, after, visible, vote
from src.data import OUT
from src.selective import take

from .aperture_eval import HOME
from .common import Trial, score, write

FOLDER = HOME / "stitch"
RANKING = OUT / "stitch_ranking.json"
DECISION = OUT / "stitch_rules.json"
FEATURES = ("base", "after", "option", "expected")


def model_file(name):
    if name not in FEATURES:
        raise ValueError(name)
    return FOLDER / f"consult-{name}.cbm"


def models():
    return {nm: CatBoostRegressor().load_model(str(model_file(nm))) for nm in FEATURES}


def fit(x, y, rounds=180):
    # All rows concern disjoint fitting questions, never the final comparison.
    m = CatBoostRegressor(
        loss_function="MultiRMSE",
        iterations=rounds,
        depth=5,
        learning_rate=0.055,
        l2_leaf_reg=12.0,
        thread_count=2,
        verbose=False,
        random_seed=790,
        allow_writing_files=False,
        border_count=64,
    )
    m.fit(x, y)
    return m


def predicted(rows, t, u, ptr, coordinates):
    """Convert exclusive wordpiece intervals to exact source spans, with no free context."""
    out = np.empty((*u.shape[:2], 4))
    for i, j in np.ndindex(u.shape[:2]):
        d = t.ids[i, j]
        a, b = u[i, j, :2].astype(int)
        assert 0 <= a < b <= ptr[d + 1] - ptr[d]
        lo = coordinates[ptr[d] + a, 0]
        hi = coordinates[ptr[d] + b - 1, 1]
        answer = t.data.docs[d][lo:hi].strip()
        em, f1 = score(answer, t.data.refs[rows[i]])
        same = t.hit[i, j]
        out[i, j] = [em, f1, same, f1 * same]
    return out


class Data:
    def __init__(self, split, cut=9):
        self.split = split
        with np.load(FOLDER / f"{split}_responses_{cut}.npz") as f:
            self.digest = str(f["digest"])
            rows, raw = f["rows"], f["raw"]
            assert int(f["bits"]) == 8
            self.t = t = Trial(split, rows=rows)
            assert np.array_equal(f["ids"], t.ids)
        self.n = n = len(rows)
        if n != dict(tune=3072, check=3072, test=10570, adv=3000)[split]:
            raise ValueError("Incomplete panel")
        assert np.array_equal(raw[:, :, 0], np.broadcast_to(np.arange(8), t.ids.shape))
        with np.load(HOME / f"{split}_query.npz") as f:
            q = np.diff(f["ptr"])[rows]
        with np.load(HOME / f"{split}_main_anchors.npz") as f:
            assert np.array_equal(f["ids"][rows], t.ids)
            self.anchor = a = f["raw"][rows]
        with np.load(HOME / f"{split}_doc.npz") as f:
            ptr = f["ptr"]
            coordinates = f["slots"]
        self.length = length = np.minimum(384, np.diff(ptr)[t.ids] + q[:, None] + 3)
        self.v = v = visible(t.p, a, length, q)
        self.z = take(raw, v.order)
        self.x = v.feature
        self.x1 = v.append(t.i, self.z[:, 0])
        self.short = take(predicted(rows, t, raw[:, :, 1:3], ptr, coordinates), v.order)
        base = np.stack([t.em, t.f1, t.hit, t.support], 2)
        self.deep = take(base, v.order)
        self.large = take(t.o, v.order)
        self.match = take(t.hit, v.order)
        self.late = t.hit.any(1) & (t.hit.argmax(1) >= 3)
        self.hard = t.hit.any(1) & (self.match.argmax(1) >= 3)
        j = v.order[t.i, v.chosen]
        self.pointer = predicted(rows, t, a, ptr, coordinates)[t.i, j]
        self.reference = base[t.i, (t.p + 1.5 * (t.o[:, :, 2] - 0.5 * t.o[:, :, 3])).argmax(1)]
        print(
            split,
            n,
            "positive late",
            self.late.sum(),
            "reference",
            self.reference.mean(0),
            flush=True,
        )

    def alternative(self, kind, n, weight=1.5, penalty=0.5):
        if kind == "short":
            j = vote(self.v.b, self.z[:, :n], weight, penalty)
            return self.short[self.t.i, j]
        if kind == "deep":
            s = self.large[:, :n, 2] - penalty * self.large[:, :n, 3]
            j = (self.v.b[:, :n] + weight * s).argmax(1)
            return self.deep[self.t.i, j]
        raise ValueError(kind)

    def table(self, ranking):
        values = [self.pointer]
        for kind in ("deep", "short"):
            for n in DEPTHS:
                rule = ranking[str(n)] if kind == "short" else {}
                values.append(self.alternative(kind, n, **rule))
        self.values = np.stack(values, 1)
        quality = self.values[:, :, 1] + 0.25 * self.values[:, :, 2]
        self.delta = quality - quality[:, :1]
        return self


def rank_check(check):
    if check.split != "check":
        raise ValueError("Only check titles set the operating weights")
    leaders, logs = {}, []
    for n in DEPTHS:
        best = -np.inf
        for w, g in product((1.5, 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 5.0), (0.5, 0.0, 1.0)):
            y = check.alternative("short", n, w, g)
            a, b, c, e = y.mean(0)
            mer = b + 0.25 * c
            logs.append(dict(n=n, weight=w, penalty=g, f1=b, hit=c, em=a, grounded=e, merit=mer))
            if mer > best:
                best = mer
                leaders[str(n)] = dict(weight=w, penalty=g)
    write("stitch_rank_check", logs)
    RANKING.write_text(json.dumps(leaders, indent=2) + "\n")
    return leaders


def option(tune, folds=6):
    """Before seeing z, estimate a continuation's payoff. Each target uses a disjoint fold."""
    group = tune.t.cluster
    unique, inv = np.unique(group, return_inverse=True)
    tag = (np.random.default_rng(515).permutation(len(unique)) % folds)[inv]
    if len(set(tag)) != folds:
        raise ValueError("Too few independent topics")
    y = tune.delta[:, 1:6]
    z = np.full(y.shape, np.nan)
    results = []
    for i in range(folds):
        start = time.perf_counter()
        train, hold = tag != i, tag == i
        assert not set(group[train]) & set(group[hold])
        model = fit(tune.x1[train], y[train])
        z[hold] = model.predict(tune.x1[hold], thread_count=1)
        results.append(
            dict(
                fold=i,
                topics=len(set(group[hold])),
                n=hold.sum(),
                error=np.sqrt(np.mean((z[hold] - y[hold]) ** 2)),
                seconds=time.perf_counter() - start,
            )
        )
    assert np.isfinite(z).all()
    write("stitch_folds", results)
    value, expected = [], []
    for rate in RATES:
        estimated = after(z, tune.v.cost, rate)
        actual = after(y, tune.v.cost, rate)
        which = estimated.argmax(1)
        value.append(actual[tune.t.i, which])
        expected.append(estimated.max(1))
    return np.column_stack(value), np.column_stack(expected)


def train():
    check = Data("check")
    ranking = rank_check(check)
    tune = Data("tune").table(ranking)
    assert tune.digest == check.digest
    observed, expected = option(tune)
    records = []
    for name in FEATURES:
        target = dict(
            base=tune.delta[:, 1:], after=tune.delta[:, 1:6], option=observed, expected=expected
        )[name]
        x = tune.x1 if name == "after" else tune.x
        begin = time.perf_counter()
        model = fit(x, target)
        model.save_model(str(model_file(name)))
        elapsed = time.perf_counter() - begin
        records.append(
            dict(
                name=name,
                digest=tune.digest,
                fit=tune.n,
                columns=x.shape[1],
                target=target.shape[1],
                bytes=model_file(name).stat().st_size,
                seconds=elapsed,
            )
        )
    write("stitch_fit_actions", records)


if __name__ == "__main__":
    train()
