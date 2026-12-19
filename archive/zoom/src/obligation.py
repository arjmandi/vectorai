"""Convert membership scores to fixed-margin binary chains and split polarity from presence."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit, logsumexp

from .clause_metric import initial

MESH = (0.5, 1.0, 2.0, 4.0, 8.0, 12.0)
ASSOCIATIONS = ("off", *(str(k) for k in MESH), "net_0.5", "net_1.0", "net_2.0")


def rate(x):
    return np.clip(expit(x), 1.0e-6, 1.0 - 1.0e-6)


def odds(y):
    return logit(np.clip(y, 1.0e-9, 1.0 - 1.0e-9))


def aligned(left, right, beta):
    """The unique attractive binary table with the given margins and log odds ratio.

    Use a positive quadratic root expression and a sum of squares for the discriminant.
    """
    a, b, u = np.broadcast_arrays(
        np.asarray(left, float), np.asarray(right, float), np.asarray(beta, float)
    )
    if not ((a > 0) & (a < 1) & (b > 0) & (b < 1) & (u >= 0) & (u <= 12)).all():
        raise ValueError("Require strictly interior margins and log odds in [0,12]")
    g = np.expm1(u)
    core = a * (1 - b) + b * (1 - a)
    center = 1 + g * core
    root = np.sqrt(1 + 2 * g * core + (g * (a - b)) ** 2)
    d = 2 * g * b * (1 - b) / (center + root)
    return b - a * d, b + (1 - a) * d


def transitions(margin, edge, ptr, name):
    x = np.asarray(margin, float)
    if name not in ASSOCIATIONS or x.shape != edge.shape:
        raise ValueError("Incompatible dependence rule")
    if name == "off":
        return x, x
    beta = np.clip(edge * float(name[4:]), 0, 12) if name.startswith("net_") else float(name)
    p, q = aligned(np.roll(x, 1, axis=0), x, beta)
    p[ptr[:-1]] = q[ptr[:-1]] = x[ptr[:-1]]
    return p, q


def losses(y, margin, edge, ptr):
    prev = np.roll(y, 1, axis=0)
    out = {}
    for name in ASSOCIATIONS:
        p, q = transitions(margin, edge, ptr, name)
        cond = np.where(prev, q, p)
        entropy = -np.where(y, np.log(cond), np.log1p(-cond))
        out[name] = float(entropy.sum())
    return out


@dataclass
class Inputs:
    score: np.ndarray
    polarity: np.ndarray
    no: np.ndarray
    yes: np.ndarray
    early: np.ndarray
    positive: np.ndarray
    mention: np.ndarray
    sign: np.ndarray
    guess: np.ndarray

    @property
    def edge(self):
        return self.yes - self.no

    @classmethod
    def shared(cls, book, states):
        early, x = np.asarray(states, float)
        s, guess = initial(book, x)
        m = np.stack([s[row].max(0) for row in book.rows])
        u = []
        for i, row in enumerate(book.rows):
            weights = np.exp(s[row] - m[i])
            u.append((x[row, :, 1] * weights).sum(0) / weights.sum(0))
        return cls(
            s, x[..., 1], x[..., 2], x[..., 3], early[..., 0], early[..., 1], m, np.array(u), guess
        )

    @classmethod
    def external(cls, book, score, logits):
        raw = np.asarray(score, float)
        c = np.asarray(logits, float)
        d = c[..., 1] - c[..., 2]
        repeated = np.repeat(d, np.diff(book.ptr), axis=0)
        return cls(
            raw,
            repeated,
            raw,
            raw,
            raw,
            repeated,
            logsumexp(c[..., 1:], axis=-1) - c[..., 0],
            d,
            np.argmax(c, axis=-1),
        )


def neighbor(score, ptr):
    last = np.roll(score, 1, axis=0)
    following = np.roll(score, -1, axis=0)
    last[ptr[:-1]] = -8
    following[ptr[1:] - 1] = -8
    return last, following


def with_topic(columns):
    n, k = columns[0].shape
    ident = np.broadcast_to(np.eye(k), (n, k, k))
    return np.concatenate([np.stack(columns, -1), ident], axis=-1)


def facts(book, x):
    s = x.score
    last, following = neighbor(s, book.ptr)
    docs = []
    loc = []
    pack = []
    for i, r in enumerate(book.rows):
        z = s[r]
        t = np.argsort(-z, axis=0, kind="stable")
        rank = np.argsort(t, axis=0)
        loc.append(rank)
        ids = t[0]

        def at(a, r=r, ids=ids):
            return a[r][ids, np.arange(len(ids))]

        peak = z.max(0)
        w = np.exp(z - peak)
        avg = (x.polarity[r] * w).sum(0) / w.sum(0)
        gloss = book.words[r][ids]
        second = np.take_along_axis(z, t[min(1, len(z) - 1)][None, :], axis=0)[0]
        stats = [
            peak,
            peak - second,
            x.mention[i],
            x.sign[i],
            at(x.polarity),
            avg,
            np.abs(avg),
            x.early[r].max(0),
            at(x.positive),
            at(x.no),
            at(x.yes),
            z.mean(0),
            np.log(w.sum(0)),
            at(last),
            at(following),
            np.log1p(gloss),
            book.cues[r][ids],
            ids / len(z),
            np.log(len(z)) * np.ones_like(peak),
        ]
        docs.append(np.stack(stats, -1))
        pack.append((np.arange(len(z)) + 0.5) / len(z))
    doc = np.array(docs)
    rank = np.vstack(loc)
    ones = np.ones_like(s)
    full = np.repeat(doc[:, :, 0], np.diff(book.ptr), axis=0)
    columns = [
        s,
        np.maximum(s, 0),
        x.no,
        x.yes,
        x.edge,
        x.early,
        np.abs(x.polarity),
        last,
        following,
        np.maximum(last, following),
        s - full,
        full,
        rank == 0,
        np.log1p(rank),
        ones * np.concatenate(pack)[:, None],
        ones * np.log1p(book.words)[:, None],
        ones * book.cues[:, None],
        s.mean(1)[:, None] * ones,
        s.max(1)[:, None] * ones,
    ]
    return with_topic(columns), with_topic([doc[..., j] for j in range(doc.shape[-1])])


def folds(texts):
    from .clause_data import digest

    names = [digest(t) for t in texts]
    index = {k: i % 5 for i, k in enumerate(sorted(set(names)))}
    return np.array([index[k] for k in names])


def regress(features, y, mask, document_ids, penalty, fold):
    from sklearn.linear_model import LogisticRegression

    a = features.reshape(-1, features.shape[-1])
    target = y.ravel()
    which = np.repeat(document_ids, y.shape[-1])
    if a.shape[0] != len(target) or len(target) != len(which):
        raise ValueError("Need one outcome per forecast")
    train = mask.ravel()

    def fit(ix):
        if len(np.unique(target[ix])) < 2:
            raise ValueError("Need both outcomes")
        learner = LogisticRegression(alpha=1.0 / penalty, max_iter=500, tol=5.0e-6).fit(
            a[ix], target[ix]
        )
        if learner.n_iter_.max() >= 500:
            raise ValueError("Logistic calibration did not converge")
        return {"w": learner.coef_[0].tolist(), "b": float(learner.intercept_[0])}

    out = np.full(len(target), np.nan)
    for k in range(fold):
        keep = which == k
        co = fit(train & ~keep)
        out[keep] = apply(a[keep], co)
    if not np.isfinite(out).all():
        raise ValueError("Incomplete cross-fitting")
    return out.reshape(y.shape), fit(train)


def apply(x, f):
    return x @ np.array(f["w"]) + f["b"]


def train_maps(book, x, answers):
    if book.name != "dev":
        raise ValueError("Development calibration only")
    z = folds(book.text)
    span, doc = facts(book, x)
    mark = answers.marked
    y = answers.tag
    jobs = [
        (
            "scale",
            x.score[..., None],
            mark,
            np.ones_like(mark),
            np.repeat(z, np.diff(book.ptr)),
            1.0,
        ),
        ("joint", span, mark, np.ones_like(mark), np.repeat(z, np.diff(book.ptr)), 0.15),
        ("present", doc, y > 0, np.ones_like(y, bool), z, 0.08),
        ("positive", doc, y == 1, y > 0, z, 0.08),
    ]
    out = {}
    saved = {}
    for name, h, t, w, f, c in jobs:
        out[name], saved[name] = regress(h, t, w, f, c, 5)
    return out, saved


def transform(book, x, saved):
    span, doc = facts(book, x)
    return {
        k: apply(h, saved[k])
        for k, h in [
            ("scale", x.score[..., None]),
            ("joint", span),
            ("present", doc),
            ("positive", doc),
        ]
    }


def grades(x, maps):
    a = rate(maps["present"])
    g = rate(maps["positive"])
    yield "raw", x.guess
    yield "post", np.stack([1 - a, a * g, a * (1 - g)], -1).argmax(-1)
    for m in range(35, 66, 5):
        for s in range(30, 71, 10):
            yield f"split_{m}_{s}", np.where(a < m / 100, 0, np.where(g >= s / 100, 1, 2))
