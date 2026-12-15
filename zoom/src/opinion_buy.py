"""Allocate statement-specific specialist work before the specialist is run."""

import numpy as np
from scipy.special import entr

from .clause_data import digest
from .obligation import folds
from .opinion_law import inspect
from .show_evidence import add_best

DIVISORS = (32, 16, 8, 4, 2)
PRIMARY = "attainable"
DIRECT = (
    "ignore_fit",
    "uncertain",
    "gap",
    "variance",
    "mention",
    "missed",
    "recoverable",
    "entropy",
    "strongest",
    "class_change",
    "disagree",
    "regret_lexical",
    "regret_shared",
)
LINEAR = ("topic", "ridge10", "ridge100")
CONTROLS = DIRECT + LINEAR + tuple("smooth_" + k for k in LINEAR)


def order(text):
    ix = sorted(range(len(text)), key=lambda i: (digest(text[i]), i))
    return [np.array(ix[k : k + 4]) for k in range(0, len(ix), 4)]


def price(book, work):
    costs = np.zeros((len(book), len(book.keys)), np.int64)
    for window in work:
        costs[window.doc, window.topic] += 1
    if np.min(costs) < 1:
        raise ValueError("Missing complete statement")
    return costs


def buy(groups, costs, pay, divisors=DIVISORS):
    if (
        pay.shape != costs.shape
        or not np.isfinite(pay).all()
        or np.min(costs) < 1
        or costs.dtype.kind not in "iu"
    ):
        raise ValueError("Invalid payments")
    if min(divisors) < 1 or np.asarray(divisors).dtype.kind not in "iu":
        raise ValueError("Invalid price menu")
    if not np.array_equal(np.sort(np.concatenate(groups)), np.arange(len(costs))):
        raise ValueError("Need a partition of the documents")
    bought = np.zeros((len(divisors), *pay.shape), bool)
    for group in groups:
        c = costs[group].ravel()
        v = pay[group].ravel()
        allowances = c.sum() // np.array(divisors)
        _, z = add_best(np.maximum(v, 0), c, allowances)
        if np.any((z * c).sum(1) > allowances) or np.any(z & (v[None, :] <= 0)):
            raise ArithmeticError("Infeasible purchase")
        bought[:, group, :] = z.reshape(len(allowances), len(group), costs.shape[1])
    return bought


def permutations(groups, costs, divisors=DIVISORS, times=4096, seed=909):
    """Marginal inclusion frequencies for whole-group randomized passes.

    A single common permutation is used for all price points in each replicate.
    """
    g = np.random.default_rng(seed)
    answer = np.zeros((len(divisors), *costs.shape))
    for group in groups:
        c = costs[group].ravel()
        perm = g.permuted(np.broadcast_to(np.arange(len(c)), (times, len(c))), axis=1)
        left = np.tile(c.sum() // np.array(divisors)[:, None], (1, times))
        hit = np.zeros((len(divisors), len(c)), np.int64)
        for k in range(len(c)):
            now = c[perm[:, k]]
            good = left >= now
            left -= now * good
            for j in range(len(divisors)):
                hit[j] += np.bincount(perm[good[j], k], minlength=len(c))
        if not np.array_equal(hit @ c, times * (c.sum() // np.array(divisors)) - left.sum(1)):
            raise ArithmeticError("Random invoice")
        answer[:, group, :] = (hit / times).reshape(len(divisors), len(group), costs.shape[1])
    return answer


def classes(x):
    m, s = x["mentioned"], x["positive"]
    return np.stack((1 - m, m * s, m * (1 - s)), axis=-1)


def regret(book, law, own, other, shown):
    current = inspect(book, law, own)["current"]
    alternative = inspect(book, {**law, "guess": other["guess"]}, shown)["current"]
    return np.maximum(0.0, current - alternative)


def primary(book, first, mask):
    return inspect(book, first, mask)["value"]


def features(book, first, mask, left, right, costs):
    """The two inputs to the first reading are shared and lexical. Both are free of public scores."""
    profile = inspect(book, first, mask)
    f = profile["complete"].mean(1)
    k = profile["fit"].mean(1)
    m, s = first["mentioned"], first["positive"]
    c = classes(first)
    ordered = np.sort(c, axis=-1)
    top = np.stack([first["prob"][r].max(0) for r in book.rows])
    a, b = classes(left), classes(right)
    delta = abs(left["prob"] - right["prob"])
    span = np.stack(
        [delta[r].sum(0) / (left["prob"][r] + right["prob"][r]).sum(0) for r in book.rows]
    )
    from .opinion_law import show

    u = show(book, left)
    v = show(book, right)
    by = {
        PRIMARY: profile["value"],
        "ignore_fit": np.maximum(0.0, 1 - profile["current"]),
        "uncertain": 1 - ordered[:, :, 2],
        "gap": 1 - (ordered[:, :, 2] - ordered[:, :, 1]),
        "variance": m * (1 - m) + m * s * (1 - s),
        "mention": m,
        "missed": m * (1 - f),
        "recoverable": m * np.maximum(0, k - f),
        "entropy": entr(c).sum(2),
        "strongest": top,
        "class_change": 0.5 * abs(a - b).sum(-1),
        "disagree": span,
        "regret_lexical": regret(book, right, v, left, u),
        "regret_shared": regret(book, left, u, right, v),
    }
    words = np.stack([book.words[r].sum() for r in book.rows])
    extra = {
        "fit": k,
        "retained": f,
        "polarity": s,
        "affirm": c[:, :, 1],
        "verdict": (left["guess"] != right["guess"]).astype(float),
        "words": np.log1p(words[:, None]) * np.ones_like(m),
        "spans": np.log1p(np.diff(book.ptr)[:, None]) * np.ones_like(m),
        "windows": np.log1p(costs),
    }
    topics = {f"claim_{i}": np.broadcast_to(z, m.shape) for i, z in enumerate(np.eye(m.shape[1]))}
    x = np.stack(list({**by, **extra, **topics}.values()), axis=-1)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite decision feature")
    return by, x


def fit(x, y):
    if y.shape != x.shape[:2] or y.size == 0 or not np.isfinite(y).all():
        raise ValueError("Need one gain per statement")
    out = {"average": float(y.mean()), "topic": ((y.sum(0) + 8 * y.mean()) / (len(y) + 8)).tolist()}
    a = x.reshape(y.size, -1)
    u = a.mean(0)
    d = np.where(a.std(0) > 1.0e-10, a.std(0), 1.0)
    a = (a - u) / d
    out.update(center=u.tolist(), scale=d.tolist())
    for lam in (10, 100):
        gram = a.T @ a + lam * np.eye(a.shape[1])
        out["ridge" + str(lam)] = np.linalg.solve(gram, a.T @ (y.ravel() - y.mean())).tolist()
    return out


def predict(x, model):
    a = (x - np.array(model["center"])) / np.array(model["scale"])
    v = {"topic": np.broadcast_to(model["topic"], x.shape[:2]).copy()}
    for key in ("ridge10", "ridge100"):
        v[key] = model["average"] + a @ np.array(model[key])
    return {**v, **{"smooth_" + k: 0.01 * np.logaddexp(0.0, y / 0.01) for k, y in v.items()}}


def out_of_fold(text, x, y):
    ids = folds(text)
    result = {k: np.empty_like(y, dtype=float) for k in CONTROLS if k not in DIRECT}
    for group in np.unique(ids):
        test = ids == group
        prediction = predict(x[test], fit(x[~test], y[~test]))
        for k, v in prediction.items():
            result[k][test] = v
    return result, fit(x, y)
