"""Fixed cross-fitted linear probes and source-level sign tests that refit in every draw."""

from dataclasses import dataclass

import numpy as np

from .scope_pair import check
from .scope_value import NULLS, SEED, TOLERANCE


def targets(y):
    check(y.ndim == 2 and y.shape[1] == 2 and ((-1 <= y) & (y < 3)).all())
    valid = (y >= 0).all(1)
    hot = np.eye(3)[np.maximum(0, y)]
    hot[~valid] = 0
    return valid, hot


def pair(x):
    return x[:, 0] - x[:, 1]


def design(x, paired):
    check(x.ndim == 3 and x.shape[1] == 2 and x.dtype == np.float64 and np.isfinite(x).all())
    return pair(x) if paired else x.reshape(-1, x.shape[-1])


@dataclass
class Transform:
    mean: np.ndarray
    divisor: np.ndarray

    def apply(self, x):
        return (x - self.mean) * self.divisor


def standard(x, paired):
    check(x.ndim == 2 and np.isfinite(x).all())
    if paired:
        active = (x != 0).any(0)
        mean = np.zeros(x.shape[1])
    else:
        active = (x != x[0]).any(0)
        mean = x.mean(0)
        mean[~active] = x[0, ~active]
    centered = x - mean
    rms = np.sqrt((centered * centered).mean(0))
    check((rms[active] > 0).all() and (rms[~active] == 0).all())
    inverse = np.zeros_like(rms)
    inverse[active] = 1 / rms[active]
    t = Transform(mean, inverse)
    z = t.apply(x)
    check(np.max(abs((z * z).mean(0) - active.astype(float))) < 1e-8)
    return t, z


def coefficients(x, y, other):
    """Normal equations or a separate least-squares problem on the augmented matrix."""
    n, d = x.shape
    check(y.shape == (n, 3) and np.isfinite(y).all() and n > 0)
    if other:
        from scipy.linalg import lstsq

        expanded = np.vstack((x, np.sqrt(n) * np.eye(d)))
        response = np.vstack((y, np.zeros((d, 3))))
        w, _, rank, _ = lstsq(expanded, response, lapack_driver="gelsy")
        check(rank == d)
    else:
        w = np.linalg.solve(x.T @ x + n * np.eye(d), x.T @ y)
    error = x.T @ (x @ w - y) / n + w
    check(np.isfinite(w).all() and float(np.max(abs(error))) < 1.0e-9)
    return w


def significance(margins):
    check(np.isfinite(margins).all())
    return np.where(abs(margins) <= TOLERANCE, 0, np.sign(margins)).astype("i1")


def fit(train, hot, apply, paired, other=False):
    """The caller supplies training targets only. Application receives a list of frozen views."""
    check(len(train) == len(hot) and (hot.sum(-1) == 1).all())
    q = design(train, paired)
    target = design(hot, paired)
    scale, x = standard(q, paired)
    add = np.zeros(3) if paired else target.mean(0)
    w = coefficients(x, target - add, other)
    res = []
    for z in apply:
        features = scale.apply(design(z, paired))
        raw = features @ w + add
        shape = (len(z), 3) if paired else (len(z), 2, 3)
        res.append(raw.reshape(shape))
    return np.stack(res), w


def folds(owner, groups, valid):
    check(owner.shape == groups.shape == valid.shape)
    check(owner.dtype.kind in "iu" and groups.dtype.kind in "iu" and valid.dtype == bool)
    check(len(np.unique(groups)) >= 2)
    tested = np.zeros_like(valid)
    for k in np.unique(groups):
        here = groups == k
        train = np.flatnonzero(valid & ~here)
        queries = np.flatnonzero(here)
        check(len(train) > 0 and len(queries) > 0 and not tested[here].any())
        check(not np.intersect1d(owner[train], owner[queries]).size)
        check(not np.intersect1d(owner[~here], owner[queries]).size)
        tested[here] = True
        yield int(k), train, queries
    check(tested.all())


def crossfit(owner, groups, y, train, apply, other=False):
    """Both operations fit once per source fold, regardless of how many outputs are tested."""
    n = len(y)
    check(len(apply) >= 1 and len(train) == n and all(z.shape == train.shape for z in apply))
    valid, hot = targets(y)
    odd = np.full((len(apply), n, 3), np.nan)
    single = np.full((len(apply), n, 2, 3), np.nan)
    weight = []
    for _k, ix, held in folds(owner, groups, valid):
        use = [x[held] for x in apply]
        for paired, out in ((False, single), (True, odd)):
            pred, w = fit(train[ix], hot[ix], use, paired, other)
            out[:, held] = pred
            weight.append(w)
    check(np.isfinite(odd).all() and np.isfinite(single).all())
    return odd, single, np.stack(weight)


def refit_matrix(owner, groups, y, x, other=False):
    """Each column is the influence of a training source on held-out pair margins."""
    valid, hot = targets(y)
    n = len(y)
    count = int(owner.max()) + 1
    check(len(np.unique(owner)) == count and owner.min() == 0)
    influence = np.zeros((n, count))
    dt = pair(hot)
    for _k, ix, held in folds(owner, groups, valid):
        scale, z = standard(pair(x[ix]), True)
        v = scale.apply(pair(x[held]))
        a = z.T @ z + len(ix) * np.eye(z.shape[1])
        if other:
            mat = v @ np.linalg.solve(a, z.T)
        else:
            mat = np.linalg.solve(a, v.T).T @ z.T
        mat *= dt[held] @ dt[ix].T
        value = np.zeros((count, len(held)))
        np.add.at(value, owner[ix], mat.T)
        check(not value[owner[held]].any())
        influence[held] = value.T
    check(np.isfinite(influence).all() and not influence[np.arange(n), owner].any())
    return influence


def random_signs(n, nulls=NULLS, seed=SEED):
    rng = np.random.default_rng(seed)
    signs = np.ones((nulls + 1, n), dtype="i1")
    signs[1:] = rng.integers(0, 2, size=(nulls, n)) * 2 - 1
    return signs


def refit_check(mat, x, owner, groups, y, signs):
    """Explicitly rerun ridge on switched targets for the first 17 source patterns."""
    valid, hot = targets(y)
    check(len(signs) >= 17)
    m = np.empty((17, len(owner)), float)
    for _k, ix, held in folds(owner, groups, valid):
        scale, z = standard(pair(x[ix]), True)
        u = scale.apply(pair(x[held]))
        for i, sig in enumerate(signs[:17]):
            altered = hot.copy()
            chang = sig[owner] == -1
            altered[chang] = altered[chang, ::-1]
            w = coefficients(z, pair(altered[ix]), False)
            m[i, held] = np.einsum("ni,ni->n", u @ w, pair(altered[held]))
    separate = (signs[:17].astype(float) @ mat.T) * signs[:17, owner]
    error = float(np.max(abs(separate - m)))
    check(error < 1e-8 and np.array_equal(significance(separate), significance(m)))
    return error


def permutation(mat, owner, y, signs, expected):
    valid, hot = targets(y)
    keep = valid & (y[:, 0] != y[:, 1])
    check(keep.any() and signs.shape == (len(signs), mat.shape[1]))
    check(np.isin(signs, (-1, 1)).all() and (signs[0] == 1).all())
    check(not mat[~keep].any())
    values = np.empty(len(signs), dtype="i4")
    stable = np.empty(len(signs), dtype="i4")
    action = mat[keep].T
    spot = owner[keep]
    for i in range(0, len(signs), 192):
        sl = slice(i, i + 192)
        b = signs[sl]
        margin = (b.astype("d") @ action) * b[:, spot]
        decision = significance(margin)
        if i == 0:
            check(np.max(abs(margin[0] - expected[keep])) < 1e-8)
            check(np.array_equal(decision[0], significance(expected[keep])))
        values[sl] = keep.sum() + decision.sum(1)
        stable[sl] = (decision == 0).sum(1)
    return values, stable
