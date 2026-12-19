"""Differentiable all-versions success, fitted only on calibration passages."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax

from .clover import Policy
from .guten import check
from .lavender import centered, compress, histories
from .lilac import structure
from .myrtle import labels

FORMS = ("current", "blank", "previous", "products", "all", "context", "ordinary", "joint", "daisy")
SINGLE = FORMS[-3:]
PENALTIES = (0.01, 0.1, 1.0)
REWARD = (0.5, 2.0)
TEMPERATURE = 0.6
SEED = 190482
FOLDS = 5


def features(raw, form):
    check(form in FORMS)
    words = raw["words"]
    small = compress(raw)
    n, k = words.shape
    if form == "products":
        left, right = np.asarray(list(combinations(range(small.shape[2]), 2))).T
        x = np.tanh(small)
        columns = [small, x[:, :, left] * x[:, :, right]]
    elif form == "previous":
        columns = [histories(small, words)]
    else:
        z = small
        if form in ("all", "context"):
            z = centered(raw["score"])
        elif form in SINGLE:
            z = centered(raw["score"][:, :, (slice(1, 2) if form == "ordinary" else slice(2, 3))])
            if form == "daisy":
                z = centered(raw["score"][:, :, [0, *range(3, raw["score"].shape[2])]])
        columns = [z]
        if form not in ("all", "current"):
            columns.append(np.broadcast_to(z[:, :1], z.shape))
    y = np.concatenate(
        [words[:, :, None] / 224.0, *[v.reshape(n, k, -1) for v in columns]], axis=-1
    )
    check(
        np.isfinite(y).all()
        and (np.abs(np.diff(y, axis=1)[np.diff(words, axis=1) == 0]) < 1e-10).all()
    )
    return y


def visible_cost(form):
    return {
        "current": 4,
        "blank": 6,
        "previous": 12,
        "products": 4,
        "all": 4,
        "context": 6,
        "ordinary": 2,
        "joint": 2,
        "daisy": 2,
    }[form]


def folds(raw):
    keys = list(dict.fromkeys(t["PassageID"] for t in raw))
    shuffled = np.random.default_rng(SEED).permutation(len(keys))
    bucket = {keys[s]: j % FOLDS for j, s in enumerate(shuffled)}
    out = np.array([bucket[t["PassageID"]] for t in raw])
    check(set(out) == set(range(FOLDS)))
    for g in structure(raw).values():
        check(len(set(out[list(g.values())])) == 1)
    return out


@dataclass
class Supervision:
    y: np.ndarray
    same: np.ndarray
    random: np.ndarray

    @classmethod
    def make(cls, raw):
        t = labels(raw)
        index = np.full(len(raw), -1, "i")
        for j, g in enumerate(structure(raw).values()):
            index[list(g.values())] = j
        check((index >= 0).all())
        same = index[:, None] * 3 + np.arange(3)
        rng = np.random.default_rng(SEED)
        perm = np.column_stack([rng.permutation(same[:, j]) for j in range(3)])
        check(np.array_equal(np.sort(perm, axis=0), np.sort(same, axis=0)))
        return cls(np.repeat(t, 3), same.ravel(), perm.ravel())

    def groups(self, method):
        if method == "joint":
            return self.same
        if method == "shuffle":
            return self.random
        check(method == "each")
        return np.arange(len(self.y))


def reward(z, y, groups, t=TEMPERATURE):
    """Gradient of the average product on a fixed set of complete groups."""
    check(z.shape == (len(y), 3) and groups.shape == y.shape)
    logs = log_softmax(z / t, axis=1)
    g = logs[np.arange(len(y)), y].copy()
    g[y < 0] = -np.inf
    products = np.exp(np.bincount(groups, weights=g))
    r = products.mean()
    grad = -np.exp(logs)
    grad[np.arange(len(y)), y] += 1.0
    grad *= products[groups, None] / (t * len(products))
    return r, grad


def objective(theta, x, y, groups, scale, rho):
    coef = theta.reshape(x.shape[1], 3)
    z = x @ coef
    use = y >= 0
    logs = log_softmax(z, axis=1)
    val = -logs[use, y[use]].mean()
    grad = np.exp(logs)
    grad[use, y[use]] -= 1
    grad[~use] = 0
    grad /= use.sum()
    if scale:
        u, g = reward(z, y, groups)
        val -= scale * u
        grad -= scale * g
    w = x.T @ grad
    w[:-1] += rho * coef[:-1]
    return val + rho * 0.5 * np.sum(coef[:-1] ** 2), w.ravel()


def optimum(features, targets, base, method, scale, rho):
    groups = targets.groups(method) if scale else None
    args = (features, targets.y, groups, scale, rho)
    result = minimize(
        objective,
        base,
        jac=True,
        method="L-BFGS-B",
        args=args,
        options={"maxiter": 300, "ftol": 1e-11, "gtol": 1e-7, "maxls": 40},
    )
    check(np.isfinite(result.fun) and np.isfinite(result.x).all() and np.isfinite(result.jac).all())
    check(result.fun <= objective(base, *args)[0] + 1e-9)
    return result


def affine(z, a, b):
    return np.column_stack([(z - a) / b, np.ones(len(z))])


def normalized(x):
    a = x.mean(0)
    b = x.std(0)
    return a, np.where(b > 1e-9, b, 1.0)


def ordinary(x, target, rho):
    use = target.y >= 0
    z = x[use]
    l2 = np.eye(x.shape[1]) * len(z) * rho
    l2[-1, -1] = 0
    return np.linalg.solve(z.T @ z + l2, z.T @ np.eye(3)[target.y[use]])


def boosted(x, target, depth):
    import lightgbm as lgb

    use = target.y >= 0
    params = dict(
        objective="multiclass",
        num_class=3,
        num_leaves=12,
        min_data_in_leaf=36,
        learning_rate=0.05,
        lambda_l2=2.0,
        seed=SEED,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
        num_threads=1,
    )
    return lgb.train(params, lgb.Dataset(x[use], label=target.y[use]), num_boost_round=depth)


def label(form, method, rho=0.0, scale=0.0):
    return f"{form}_{method}_{int(rho * 100)}_{int(scale * 10)}"


def policy(tag, hold=False):
    a, m, b, c = tag.split("_")
    return Policy(
        "lavender",
        tag + ("_keep" if hold else ""),
        a,
        "keep" if hold else "read",
        m,
        visible_cost(a),
        int(a not in ("current", "products", "all")),
        int(m == "joint"),
        int(b) * 100 + int(c),
    )


def predict(train, target, observed, form):
    check(train.ndim == 2 and len(train) == len(target.y))
    a, b = normalized(train)
    x = affine(train, a, b)
    n, k, d = observed.shape
    query = affine(observed.reshape(n * k, d), a, b)
    start = np.zeros(3 * x.shape[1])
    for rho in PENALTIES:
        baseline = optimum(x, target, start, "log", 0.0, rho)
        linear = ordinary(x, target, rho)

        def output(q, label):
            scores = query @ q.reshape(x.shape[1], 3)
            check(np.isfinite(scores).all())
            w = np.concatenate([a, b, q.ravel()])
            return (
                label,
                scores.argmax(1).reshape(n, k).astype("i1"),
                sha256(w.tobytes()).hexdigest(),
            )

        yield (*output(linear, label(form, "ridge", rho)), None)
        yield (*output(baseline.x, label(form, "log", rho)), baseline)
        if form in SINGLE:
            continue
        for method in ("joint", "each", "shuffle"):
            for scale in REWARD:
                v = optimum(x, target, baseline.x, method, scale, rho)
                yield (*output(v.x, label(form, method, rho, scale)), v)
    for iters in (32, 96):
        model = boosted(x, target, iters)
        h = sha256(a.tobytes() + b.tobytes() + model.model_to_string().encode()).hexdigest()
        p = model.predict(query, num_threads=1)
        check(np.isfinite(p).all())
        yield label(form, "boost", 0, iters / 10), p.argmax(1).reshape(n, k).astype("i1"), h, None


def keep(votes, words):
    n = len(words)
    check(votes.shape[:2] == words.shape and votes.ndim == 3)
    first = (words > 0).argmax(1)
    k = np.minimum(np.arange(words.shape[1])[None], first[:, None])
    return votes[np.arange(n)[:, None], k]
