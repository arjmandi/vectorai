"""Training-only grouping. The stored linear map has no group or edit inputs."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve
from scipy.linalg.blas import dsyrk

from .clover_features import blocks
from .guten import check
from .lilac import ANSWERS, structure
from .lilac_grade import normalized


@dataclass(frozen=True)
class Targets:
    use: np.ndarray
    label: np.ndarray
    group: np.ndarray

    @classmethod
    def make(cls, raw):
        t = [normalized(r["label"]) for r in raw]
        y = np.array([ANSWERS.index(k) if k in ANSWERS else -1 for k in t], "i")
        group = np.full(len(y), -1, "i")
        for i, v in enumerate(structure(raw).values()):
            group[list(v.values())] = i
        check((group >= 0).all())
        g = (group[:, None] * 3 + np.arange(3)[None, :]).ravel()
        label = np.repeat(y, 3)
        use = np.flatnonzero(label >= 0)
        check(len(use) > 0)
        return cls(use, label[use], np.unique(g[use], return_inverse=True)[1])

    def means(self, x):
        check(x.ndim == 2 and len(x) == len(self.group))
        # P = Z Z^T for the normalized group indicators Z, without materializing P.
        n = np.bincount(self.group)
        check(n.min() >= 1)
        out = np.zeros((len(n), x.shape[1]), "d")
        for row, k in zip(x, self.group, strict=True):
            out[k] += row
        return out / np.sqrt(n[:, None])


def gram(x):
    check(x.dtype == np.dtype("d") and x.flags.c_contiguous)
    mat = dsyrk(1, x.T, trans=0, lower=0)
    # Copy the upper half into the lower half. Self-products are not doubled.
    for j in range(len(mat)):
        mat[j + 1 :, j] = mat[j, j + 1 :]
    return mat


def standardize(raw, y):
    output = []
    offsets = []
    factors = []
    for b in raw:
        x = b[y.use].astype("d")
        check(x.ndim == 2 and len(x) == len(y.group))
        mean = x.mean(axis=0)
        x -= mean
        scale = (
            1
            / np.maximum(np.sqrt(np.einsum("ij,ij->j", x, x) / len(x)), 1e-5)
            / np.sqrt(x.shape[1])
        )
        x *= scale
        offsets.append(mean)
        factors.append(scale)
        output.append(x)
    return (
        np.ascontiguousarray(np.column_stack(output)),
        np.concatenate(offsets),
        np.concatenate(factors),
    )


def linear(raw, y, policies):
    x, m, s = standardize(raw, y)
    z = np.eye(3)[y.label]
    rate = z.mean(0)
    z -= rate
    p = np.ascontiguousarray(y.means(x))
    q = y.means(z)
    a = gram(x) / len(x)
    b = x.T @ z / len(x)
    delta = a - gram(p) / len(x)
    response = b - p.T @ q / len(x)
    check(np.diag(delta).min() > -1e-9)
    params = []
    biases = []
    norms = []
    for f in policies:
        check(f.kind == "ridge" and f.graph >= 0 and f.setting > 0)
        aa = a + f.graph * delta
        aa.flat[:: len(aa) + 1] += f.setting / 100
        bb = b + f.graph * response
        beta = solve(aa, bb, assume_a="pos")
        resid = np.max(abs(aa @ beta - bb))
        check(resid < 1e-9)
        params.append(s[:, None] * beta)
        biases.append(rate - m @ params[-1])
        norms.append(resid)
    return dict(
        matrix=np.column_stack(params), bias=np.concatenate(biases), residual=np.asarray(norms)
    )


def boosted(raw, y):
    import lightgbm as lgb

    x = np.ascontiguousarray(np.column_stack([v[y.use] for v in raw]), dtype="f")
    params = dict(
        objective="multiclass",
        num_class=3,
        learning_rate=0.055,
        num_leaves=12,
        min_data_in_leaf=36,
        lambda_l2=2,
        feature_fraction=0.72,
        max_bin=63,
        num_threads=1,
        force_col_wise=True,
        deterministic=True,
        seed=83615,
        verbosity=-1,
    )
    check(set(y.label) == {0, 1, 2})
    net = lgb.train(params, lgb.Dataset(x, label=y.label), num_boost_round=96)
    return dict(model=np.asarray(net.model_to_string()), columns=np.array(x.shape[1]))


def fit(data, d, y):
    raw = blocks(data, d, (1, 2, 3))
    if d.kind == "ridge":
        return linear(raw, y, tuple(d.policies()))
    return boosted(raw, y)


def infer(raw, model, d):
    policies = tuple(d.policies())
    if d.kind == "ridge":
        b, w = model["bias"], model["matrix"]
        offset = 0
        value = None
        for x in raw:
            if value is None:
                value = np.broadcast_to(b, (len(x), len(b))).copy()
            k = x.shape[1]
            value += x.astype("d") @ w[offset : offset + k]
            offset += k
        check(offset == len(w) and np.isfinite(value).all())
        return value.reshape(len(value), len(policies), 3)
    import lightgbm as lgb

    net = lgb.Booster(model_str=str(model["model"]))
    x = np.ascontiguousarray(np.column_stack(list(raw)), dtype="f")
    check(x.shape[1] == int(model["columns"]))
    return np.stack(
        [net.predict(x, num_iteration=p.setting, num_threads=1) for p in policies], axis=1
    )


def predict(data, d, model):
    values = infer(blocks(data, d), model, d)
    check(np.isfinite(values).all())
    decision = values.argmax(2).astype("i1").reshape(len(data.lookup), 4, -1)
    for j, p in enumerate(d.policies()):
        yield p, decision[:, :, j]
