"""Original training panels and matched interval losses. No reader output is reused as a label."""

from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter as clock

import numpy as np

from .azalea_model import teach
from .fable_model import LogChoice
from .guten import check
from .guten_estimate import SEED, TARGETS, Examples, candidates, train
from .sycamore import Score
from .tulip import ROOT

HOME = ROOT / "tmp" / "sycamore"
BASE = "raw16"
METHODS = ("exact", "field", "gentle", "separate", "near")
ALL = (*TARGETS, *METHODS)
MULT = {"field": 3.0, "gentle": 1.0, "separate": 3.0}
PILOT = 12


def guard_spans(g, t):
    return np.column_stack((g.left[t[:, 0]], g.right[t[:, 1]]))


def hash_arrays(arrays):
    h = sha256()
    for x in arrays:
        z = np.ascontiguousarray(x)
        h.update(str((z.shape, z.dtype.str)).encode("ascii"))
        h.update(memoryview(z))
    return h.hexdigest()


@dataclass
class Panel:
    regional: dict
    exact: Examples
    near: np.ndarray
    spans: np.ndarray
    true: np.ndarray

    @classmethod
    def make(cls, reg, labels, d, clauses, ref, g, r, c):
        group, active, _ = candidates(reg, labels, d)
        check(np.array_equal(np.column_stack(np.where(active)), np.column_stack((r, c))))
        keep = clauses.sizes > 1
        exact = teach(clauses, ref, "exact")
        near = teach(clauses, ref, "near")
        check(np.array_equal(exact.x, near.x) and (near.counts == exact.counts).all())
        spans = guard_spans(g, clauses.spans[keep[clauses.groups]])
        true = guard_spans(g, ref[keep])
        return cls(group, exact, near.y, spans, true)

    @classmethod
    def join(cls, rows):
        group = {k: Examples.join([r.regional[k] for r in rows]) for k in TARGETS}
        return cls(
            group,
            Examples.join([r.exact for r in rows]),
            np.concatenate([r.near for r in rows]),
            np.vstack([r.spans for r in rows]),
            np.vstack([r.true for r in rows]),
        )

    def stamp(self):
        out = [self.spans, self.true, self.near]
        for x in [self.exact, *self.regional.values()]:
            out.extend((x.x, x.y))
            if x.counts is not None:
                out.append(x.counts)
        return hash_arrays(out)

    def inputs(self, task):
        if task in TARGETS:
            return self.regional[task]
        check(task in METHODS)
        x = self.exact
        if task == "near":
            return Examples(x.x, x.names, self.near, x.counts).audit()
        return x

    def objective(self, task):
        data = self.inputs(task)
        check(task in METHODS)
        return Score(
            data.counts,
            data.y,
            self.spans,
            self.true,
            MULT.get(task, 0.0),
            "marginal" if task == "separate" else "joint",
        )

    def compatibility(self):
        f = self.objective("exact")
        x = self.exact
        g = LogChoice(x.y, x.counts)
        z = np.random.default_rng(SEED).normal(size=len(x.x))
        a = np.array(f(z, None))
        b = np.array(g(z, None))
        diff = float(np.max(abs(a - b)))
        check(diff < 1.0e-12)
        return diff


def solve(panel, k, short):
    data = panel.inputs(k)
    steps = PILOT if short else 96 if k in TARGETS else 110
    start = clock()
    if k not in MULT:
        model, stats = train(data, k if k in TARGETS else "extent", steps=steps)
        loss = stats["loss"]
        extra = 0.0
    else:
        import lightgbm as lgb

        obj = panel.objective(k)
        pars = dict(
            objective=obj,
            metric="None",
            min_data_in_leaf=42,
            lambda_l2=2.0,
            learning_rate=0.07,
            num_leaves=11,
            max_depth=4,
            max_bin=63,
            num_threads=1,
            seed=SEED,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
        model = lgb.train(pars, lgb.Dataset(data.x, label=data.y), num_boost_round=steps)
    pred = model.predict(data.x, raw_score=True, num_threads=1)
    if k in MULT:
        raw, field, _, _ = obj.evaluate(pred)
        loss = raw / len(data.counts)
        extra = field / len(data.counts)
    check(np.isfinite(pred).all() and np.isfinite(loss) and np.isfinite(extra))
    weights = model.model_to_string()
    output = dict(names=data.names, model=weights)
    info = dict(
        task=k,
        rows=len(data.x),
        features=len(data.names),
        groups=0 if data.counts is None else len(data.counts),
        steps=steps,
        trees=model.num_trees(),
        loss=float(loss),
        placement=float(extra),
        strength=MULT.get(k, 0.0),
        prediction=hash_arrays([pred]),
        weights=sha256(weights.encode()).hexdigest(),
        elapsed=clock() - start,
    )
    return output, info


def model_file(mode, short):
    return HOME / ((("pilot-" if short else "") + mode) + ".json")
