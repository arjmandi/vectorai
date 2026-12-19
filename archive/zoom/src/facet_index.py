"""Length-conditioned responses and passage priors. No reference annotations or query history."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, softmax

from .connections import Dictionary
from .novel_hops import standard


def source_properties(docs):
    """Reusable measures of recurrence and relative concentration for a source."""
    d = Dictionary.build(docs)
    n = len(docs)
    if d.count.nnz == 0:
        return np.zeros((n, 21), "f")
    totals = np.asarray(d.count.sum(axis=1)).ravel()
    incidence = d.count.copy()
    incidence.data.fill(1)
    count = np.diff(incidence.indptr)
    cap = d.stats[:, 7]
    popular = d.df / n
    weight = -np.log(np.maximum(popular, 1 / n))
    index = incidence.tocoo()
    cols = [
        count,
        totals,
        count / np.maximum(1, totals),
        totals / np.maximum(1, [len(t.split()) for t in docs]),
        (incidence @ weight) / np.maximum(count, 1),
    ]
    for kind in (popular, cap * popular, cap**3 * np.sqrt(popular), cap):
        top = np.zeros(n)
        np.maximum.at(top, index.row, kind[index.col])
        cols.extend(
            [
                incidence @ kind,
                top,
                (d.count @ kind) / np.maximum(totals, 1),
                (incidence @ kind) / np.maximum(count, 1),
            ]
        )
    return np.column_stack(cols).astype("f")


def center(m, bins, shrink=25):
    """Standardize each query channel among passages of comparable length."""
    n = len(bins)
    x = np.asarray(m, "f")
    if n != len(x) or not n or not np.isfinite(x).all() or shrink <= 0:
        raise ValueError("Invalid response table")
    out = np.empty_like(x)
    mean = x.mean(axis=0)
    var = x.var(axis=0)
    for group in np.unique(bins):
        selected = bins == group
        values = x[selected]
        local = values.mean(axis=0)
        global_share = shrink / (len(values) + shrink)
        mu = local + global_share * (mean - local)
        sigma2 = (
            global_share * var
            + (1 - global_share) * values.var(axis=0)
            + global_share * (1 - global_share) * (mean - local) ** 2
        )
        out[selected] = (values - mu) / np.sqrt(np.maximum(sigma2, 1e-10))
    return out


def interleave(a, b, count):
    """Merge two ordered streams without counting a passage twice."""
    if count < 1 or len(a) < count or len(b) < count:
        raise ValueError("Bad count")
    result = np.empty(count, int)
    size = 0
    used = set()
    for i, j in zip(a, b, strict=True):
        for witness in (i, j):
            if witness not in used:
                used.add(witness)
                result[size] = witness
                size += 1
                if size == count:
                    return result
    raise ValueError("Too many duplicate passages")


def moments(m):
    """Do not tell a local model how other candidates cover unmet topics."""
    high = np.sort(m, axis=1)[:, ::-1]
    return np.column_stack(
        [
            m.mean(1),
            m.std(1),
            high[:, 0],
            high[:, :4].mean(1),
            high[:, :8].mean(1),
            np.mean(m > 1, 1),
            np.mean(m > 2, 1),
            np.mean(m > 3, 1),
        ]
    )


@dataclass
class Panel:
    ids: np.ndarray
    raw: np.ndarray
    adjusted: np.ndarray
    features: np.ndarray
    prior: np.ndarray
    kernel: np.ndarray


def panel(scores, tokens, sizes, width=192):
    """One query. All column centers use the source only."""
    a = np.asarray(scores, "f")
    t = np.asarray(tokens, "f")
    lengths = np.asarray(sizes)
    if (
        a.shape != (len(lengths), 4)
        or t.ndim != 2
        or t.shape[0] != len(lengths)
        or t.shape[1] < 2
        or not np.isfinite(a).all()
        or not np.isfinite(t).all()
        or np.any(lengths <= 0)
    ):
        raise ValueError("Check passage by channel shapes")
    bins = np.minimum(9, np.floor(np.log2(lengths)).astype(int))
    z = standard(a, axis=0)
    zt = standard(t, axis=0)
    leveled = center(a, bins)
    m = center(t, bins)
    blend = 0.65 * m + 0.35 * zt
    factors = np.array([1, 2, 3, 1], "f")
    raw = z @ factors
    corrected = leveled @ factors
    short = np.partition(blend, -min(5, blend.shape[1]), axis=1)[:, -5:].mean(axis=1)
    adjusted = 0.7 * corrected + 0.3 * raw + 2.5 * standard(short, axis=0)
    top = np.argsort(-raw, kind="stable")[:width]
    second = np.argsort(-adjusted, kind="stable")[:width]
    ids = interleave(top, second, width)
    # A finite, bounded response for each ColBERT query token. Equal weights, including mask tokens.
    response = 0.03 + 0.97 * expit(1.7 * (blend[ids] - 2.0))
    logit = 0.52 * standard(raw[ids], 0) + 0.48 * standard(adjusted[ids], 0)
    prior = softmax(np.clip(logit, -4.5, 6).astype("d") * 1.15)
    features = np.column_stack(
        [
            leveled[ids],
            raw[ids],
            corrected[ids],
            adjusted[ids],
            logit,
            moments(zt[ids]),
            moments(m[ids]),
            moments(blend[ids]),
            short[ids],
            response.mean(1),
            response.max(1),
            response.std(1),
        ]
    )
    return Panel(ids, top, second, features.astype("f"), prior, response.astype("f"))


def novel_order(p, k, count, weight=0.6, greedy="novel"):
    """Greedy diversification comparators. K is a positive bounded response, not a probability fit."""
    if not 0 < count <= len(p) or weight < 0 or weight > 1:
        raise ValueError("Invalid number or mixture")
    p, k = np.asarray(p), np.asarray(k)
    if k.ndim != 2 or len(p) != len(k) or k.min() <= 0 or k.max() > 1:
        raise ValueError("Bad coverage table")
    remaining = np.ones(k.shape[1])
    selected = np.zeros(len(p), bool)
    out = np.empty(count, int)
    for t in range(count):
        if greedy == "novel":
            bonus = k @ remaining / k.shape[1]
        elif greedy == "gain":
            bonus = np.log1p(k / remaining).mean(1)
        else:
            raise ValueError("Unknown gain")
        utility = (1 - weight) * p / p.max() + weight * bonus
        utility[selected] = -np.inf
        pick = np.argmax(utility)
        selected[pick] = True
        out[t] = pick
        if greedy == "novel":
            remaining *= 1 - k[pick]
        else:
            remaining += k[pick]
    return out
