"""Condition on each matching copy, preserving a common empirical length distribution."""

from dataclasses import dataclass

import numpy as np

from .guten import check
from .marigold import SEED, clamp, response
from .native import extension


def probability(x, y):
    import lightgbm as lgb

    pars = dict(
        objective="binary",
        metric="None",
        min_data_in_leaf=50,
        lambda_l2=2.0,
        learning_rate=0.065,
        num_leaves=15,
        max_depth=5,
        max_bin=63,
        num_threads=1,
        seed=SEED,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )
    model = lgb.train(pars, lgb.Dataset(x, label=y), num_boost_round=130)
    return model


def forest(x, lengths, count=72):
    from sklearn.ensemble import ExtraTreesRegressor

    check((lengths >= 1).all() and lengths.shape == (len(x), 2))
    t = response(lengths).reshape(len(x), -1)
    model = ExtraTreesRegressor(
        n_estimators=count,
        min_samples_leaf=32,
        max_features=0.6,
        random_state=SEED,
        n_jobs=1,
        bootstrap=False,
    )
    model.fit(x, t)
    root = []
    nodes = []
    threshold = []
    hist = []
    leaves = 0
    size = 0
    for tree in model.estimators_:
        root.append(size)
        a = tree.tree_
        leaf = a.children_left == -1
        check(np.array_equal(leaf, a.children_right == -1))
        band = np.full(len(leaf), -1, "i")
        band[leaf] = leaves + np.arange(leaf.sum())
        kids = np.column_stack([a.children_left + size, a.children_right + size, a.feature, band])
        nodes.append(kids)
        threshold.append(a.threshold.copy())
        ids = band[tree.apply(x)] - leaves
        h = np.zeros((leaf.sum(), 2, lengths.max()), "i4")
        for j in range(2):
            np.add.at(h[:, j], (ids, lengths[:, j] - 1), 1)
        check(np.array_equal(h.sum(2)[:, 0], a.n_node_samples[leaf]) and (ids >= 0).all())
        hist.append(h)
        size += len(leaf)
        leaves += leaf.sum()
    data = dict(
        root=np.array(root, "i"),
        nodes=np.ascontiguousarray(np.vstack(nodes), "i"),
        threshold=np.concatenate(threshold),
        counts=np.vstack(hist),
    )
    result = Law(data)
    valid = np.arange(0, len(x), max(1, len(x) // 75))
    test = x[valid]
    approx = result.predict(test)
    precise = model.predict(test).reshape(len(valid), 2, -1)
    check(
        np.allclose(
            approx @ response(np.arange(1, lengths.max() + 1)), precise, atol=2e-14, rtol=0.0
        )
    )
    return data


@dataclass
class Law:
    packed: dict

    def predict(self, x):
        p = self.packed
        y = extension("marigold").law(x, p["root"], p["nodes"], p["threshold"], p["counts"])
        check(np.allclose(y.sum(2), 1.0, atol=1e-12, rtol=0) and (y >= 0).all())
        return y


@dataclass
class Model:
    width: int
    features: tuple
    machine: object
    law: Law

    @classmethod
    def open(cls, f):
        import lightgbm as lgb

        with np.load(f) as z:
            fields = tuple(z["names"].tolist())
            machine = lgb.Booster(model_str=z["classifier"].item())
            check(machine.num_feature() == len(fields))
            law = Law({k: z[k] for k in ("nodes", "root", "threshold", "counts")})
        return cls(len(fields), fields, machine, law)

    def estimate(self, x, names, ranks):
        check(tuple(names[: self.width]) == self.features)
        a = np.ascontiguousarray(x[:, : self.width], "f")
        p = clamp(self.machine.predict(a, num_threads=1), ranks)
        return p, self.law.predict(a)
