"""Nested forecasts for a core's relevance and possible extent. Only numeric observations."""

import json
from dataclasses import dataclass
from time import perf_counter as clock

import numpy as np
from scipy.special import expit, softmax

from .fable_model import LogChoice
from .guten import check
from .guten_clauses import CUTS
from .guten_features import SOURCES

TARGETS = ("middle", "center", "rank")
INDEX = tuple((s, t) for s in SOURCES for t in TARGETS) + tuple((s, "extent") for s in CUTS)
SEED = 65907


@dataclass(frozen=True)
class Examples:
    x: np.ndarray
    names: tuple[str, ...]
    y: np.ndarray
    counts: np.ndarray | None = None

    def audit(self):
        check(self.x.ndim == 2 and self.x.shape == (len(self.y), len(self.names)))
        check(
            len(self.x) > 0
            and np.isfinite(self.x).all()
            and len(set(self.names)) == len(self.names)
        )
        check(
            self.y.ndim == 1
            and np.isfinite(self.y).all()
            and (self.y >= 0).all()
            and (self.y <= 1).all()
        )
        if self.counts is not None:
            check(
                self.counts.ndim == 1
                and self.counts.dtype.kind in "iu"
                and self.counts.sum() == len(self.x)
            )
            check(
                (self.counts >= 2).all()
                and np.allclose(
                    np.add.reduceat(self.y, np.r_[0, np.cumsum(self.counts[:-1])]), 1, atol=1.0e-6
                )
            )
        return self

    @classmethod
    def join(cls, examples):
        check(len(examples) > 0)
        first = examples[0]
        check(
            all(
                (r.counts is None) == (first.counts is None) and r.names == first.names
                for r in examples
            )
        )
        return cls(
            np.concatenate([r.x for r in examples]),
            first.names,
            np.concatenate([r.y for r in examples]),
            None if first.counts is None else np.concatenate([r.counts for r in examples]),
        ).audit()


def candidates(observed, subject, data):
    active, offset, hits = subject.events(data, observed.anchor)
    x = observed.x
    n, m, d = x.shape
    outcomes = hits.astype("d").mean(2)
    result = {}
    for name, y in (("middle", active), ("center", outcomes)):
        result[name] = Examples(x.reshape(-1, d), observed.names, y.ravel().astype("d")).audit()
    count = active.sum(1)
    good = count > 0
    check(good.any())
    result["rank"] = Examples(
        x[good].reshape(-1, d),
        observed.names,
        (active[good] / count[good, None]).ravel(),
        np.full(good.sum(), m),
    ).audit()
    check(n == len(count))
    return result, active, offset


def condition(observations, actual, scale=3.0):
    check(scale > 0 and actual.shape == (len(observations.sizes), 2))
    distance = observations.inside(actual)
    keep = observations.sizes > 1
    mask = keep[observations.groups]
    prob = observations.probability(-distance / scale)
    return Examples(
        observations.x[mask], observations.names, prob[mask], observations.sizes[keep]
    ).audit()


def train(example, tag, steps=None):
    import lightgbm as lgb

    x = example.x
    y = example.y
    counts = example.counts
    multi = counts is not None
    check(tag in (*TARGETS, "extent"))
    check(multi == (tag in ("rank", "extent")))
    rounds = steps or (110 if tag == "extent" else 96)
    objective = LogChoice(y, counts) if multi else "cross_entropy" if tag == "center" else "binary"
    par = dict(
        objective=objective,
        metric="None",
        min_data_in_leaf=42 if multi else 60,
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
    fit = lgb.Dataset(x, label=y)
    start = clock()
    model = lgb.train(par, fit, num_boost_round=rounds)
    elapsed = clock() - start
    z = model.predict(x, raw_score=True, num_threads=1)
    check(np.isfinite(z).all() and z.shape == y.shape)
    if multi:
        prob = objective.probability(z)
        loss = -np.sum(y * np.log(np.maximum(prob, 1e-50))) / len(counts)
    else:
        loss = np.mean(np.logaddexp(0, z) - y * z)
    info = dict(
        examples=len(x),
        groups=0 if counts is None else len(counts),
        inputs=x.shape[1],
        steps=rounds,
        trees=model.num_trees(),
        loss=float(loss),
        seconds=elapsed,
    )
    return model, info


def join_outputs(record):
    """Fixed combination before normalization, using only individual observed scores."""
    check(tuple(record) == TARGETS)
    a, c, r = (record[k] for k in TARGETS)
    check(a.ndim == 2 and a.shape == c.shape == r.shape and np.isfinite([a, c, r]).all())
    return dict(
        middle=a,
        center=c,
        rank=r,
        blend=0.5 * a + 0.5 * r,
        mix=0.4 * a + 0.4 * r + 0.2 * c,
        probability=expit(a),
        direct=expit(c),
    )


def choice(z, power=1.0, keep=None):
    check(z.ndim == 2 and np.isfinite(z).all() and np.isfinite(power) and power >= 0)
    if keep is None:
        keep = z.shape[1]
    check(1 <= keep <= z.shape[1])
    top = np.argsort(-z, axis=1, kind="stable")[:, :keep]
    p = softmax(power * np.take_along_axis(z, top, axis=1), axis=1)
    return top, p


class Models:
    def __init__(self, path):
        import lightgbm as lgb

        raw = json.loads(path.read_bytes())
        self.entries = {}
        for s, t in INDEX:
            item = raw[s + "." + t]
            self.entries[s, t] = (tuple(item["inputs"]), lgb.Booster(model_str=item["model"]))
        check(len(raw) == len(INDEX))

    def predict(self, s, t, names, x):
        reference, model = self.entries[s, t]
        check(tuple(names) == reference and x.shape[-1] == len(names))
        a = np.ascontiguousarray(x.reshape(-1, x.shape[-1]))
        z = model.predict(a, num_threads=1, raw_score=True)
        check(np.isfinite(z).all())
        return z.reshape(x.shape[:-1])

    def location(self, k, x):
        return join_outputs({tag: self.predict(k, tag, x.names, x.x) for tag in TARGETS})

    def extent(self, k, batch):
        return self.predict(k, "extent", batch.names, batch.x)
