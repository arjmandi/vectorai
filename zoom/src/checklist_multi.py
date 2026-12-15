"""Question-specific and reusable evidence signals for the MultiRC reading task."""

import hashlib
import re
from collections import Counter

import numpy as np

from .checklists import HOME

WORD = re.compile(r"[^\W_]+")
STOP = set(
    "the a an about of and that to this their its his her i he she him they for we it any at by in"
    " on is you was has would could did can does not as if with who from what how whom where there"
    " when why into are were be then them all have do which had".split()
)


def tokens(s):
    return WORD.findall(s.lower())


def neighbours(a, step):
    other = np.arange(len(a)) + step
    p = a[np.clip(other, 0, len(a) - 1)]
    return np.where((other[:, None] >= 0) & (other[:, None] < len(a)), p, 0)


def relative(a, links):
    """Make equal values exchangeable. Do not rank ties by the order of the questions."""
    top = a.max(0)
    rank = (a[None] > a[:, None]).sum(1)
    left = neighbours(a, -1)
    right = neighbours(a, 1)
    z = (a - a.mean(0)) / np.maximum(1e-6, a.std(0))
    n = len(a)
    similar = (links @ z) / np.maximum(links.sum(1, keepdims=True), 1e-5)
    peak = np.maximum(links[:, :, None] * z[None], 0).max(1)
    ahead = np.maximum.accumulate(a, axis=0)
    later = np.maximum.accumulate(a[::-1], axis=0)[::-1]
    return [
        a,
        a - top,
        rank,
        rank / n,
        z,
        left,
        right,
        neighbours(a, -2),
        neighbours(a, 2),
        np.maximum(left, right),
        a - ahead,
        a - later,
        similar,
        peak,
        a - a.mean(1, keepdims=True),
        a - a.max(1, keepdims=True),
        top,
        a.std(0),
    ]


def lexical(req):
    n, d = req.shape
    x = [tokens(t) for t in req.parts]
    y = [tokens(t) for t in req.questions]
    freq = Counter(w for row in x for w in set(row))
    w = {k: np.log((n + 0.5) / (v + 0.5)) + 0.05 for k, v in freq.items()}
    plain = np.zeros((n, d, 11), "f")
    for j, q in enumerate(y):
        clean = set(q) - STOP
        pair = set(zip(q[:-1], q[1:], strict=True))
        target = sum(w.get(k, 0) for k in sorted(clean))
        match = set(q)
        for i, t in enumerate(x):
            found = clean.intersection(t)
            weighted = sum(w[k] for k in sorted(found))
            plain[i, j] = [
                len(found),
                len(found) / max(len(t), 1),
                len(found) / max(len(clean), 1),
                weighted,
                weighted / max(target, 1e-6),
                weighted / max(len(t), 1) ** 0.5,
                len(match.intersection(t)),
                max((w[k] for k in found), default=0.0),
                sum(freq[k] == 1 for k in found),
                len(pair.intersection(zip(t[:-1], t[1:], strict=True))),
                len(clean),
            ]
    return plain


def features(req, passage, query, cross=None):
    n, d = req.shape
    if len(passage) != n or len(query) != d or (cross is not None and cross.shape != (n, d)):
        raise ValueError("Check neural evidence shapes")
    links = passage @ passage.T
    np.fill_diagonal(links, 0)
    links = np.maximum(0, links) ** 4
    lex = lexical(req)
    c = req.cost[:, None]
    loc = np.arange(n)[:, None]
    cols = [
        c,
        c / c.mean(),
        neighbours(c, 1),
        neighbours(c, -1),
        loc,
        loc / n,
        n - loc,
        n,
        np.array([len(q.split()) for q in req.questions]),
        links.max(1)[:, None],
        links.mean(1)[:, None],
        *np.moveaxis(lex, 2, 0),
    ]
    for expr in (r"\d", "[?]", "['\"“”]", r"\b[A-Z][a-z]+", r"\b(?:not|never|no)\b"):
        cols.append(np.array([len(re.findall(expr, t)) for t in req.parts])[:, None])
        cols.append(np.array([len(re.findall(expr, t)) for t in req.questions]))
    for word in ["what", "why", "how", "would", "when", "who", "where", "which"]:
        cols.append(np.array([word in tokens(t) for t in req.questions]))
    bge = passage @ query.T
    for a in (lex[:, :, 3], bge):
        cols.extend(relative(a, links))
    if cross is not None:
        cols.extend(relative(cross, links))
    a = np.stack([np.broadcast_to(z, (n, d)) for z in cols], axis=-1).astype("f")
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite evidence feature")
    return a, bge


def load_multi(requests, split):
    """The saved rows are indexed by text, never by answer choice or label."""
    pairs = [(q, s) for r in requests for s in r.parts for q in r.questions]
    with np.load(HOME / f"multi-{split}.npz") as f:
        if str(f["tag"]) != hashlib.sha256(repr(pairs).encode()).hexdigest():
            raise ValueError("Stale neural inputs")
        passage, query, response = (f[k] for k in ("passage", "query", "response"))
        receipt = {"split": split}
        for k in ["npass", "nq", "ncross"]:
            z = f[k]
            receipt.update({k: len(z), k + "_tokens": z.sum(), k + "_at_limit": (z == 256).sum()})
        receipt["padded"] = int(f["padded"])
        receipt.update(dict(zip(["setup", "index", "query", "cross"], f["elapsed"], strict=True)))
    i = j = t = 0
    inputs = []
    for req in requests:
        n, d = req.shape
        inputs.append((passage[i : i + n], query[j : j + d], response[t : t + n * d].reshape(n, d)))
        i, j, t = i + n, j + d, t + n * d
    if (i, j, t) != (len(passage), len(query), len(response)):
        raise ValueError("Stale cache length")
    return inputs, receipt
