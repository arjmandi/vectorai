"""Retrieval features on all supplied page candidates. This side cannot open marks."""

import hashlib
import math
import re
from collections import defaultdict
from functools import lru_cache

import numpy as np
import orjson
from scipy.signal import lfilter

from .caraway import BASE, inputs, normalized, original, records
from .guten import check
from .guten_terms import STOP, TERM, stem

LEAD = {"who", "what", "how", "where", "when", "why", "which", "whose"}
NUMBER = re.compile(r"\d")
YEAR = re.compile(r"(?:1[0-9]{3}|20[0-9]{2})(?:\D|$)")
NEG = re.compile(r"\b(?:not|no|never|cannot|none|without|neither|unless|except)\b|n['’]t\b", re.I)


def fold(title):
    data = b"caraway-fold|" + normalized(title).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:4], "little") % 4


def pages(r):
    name = r["shard"]
    ref = next(v for v in records("split") if v["shard"] == name)
    spec = orjson.loads((BASE / (name + "-selection.json")).read_bytes())
    proof = []
    for s, k, b in zip(inputs(r), spec["mode"], spec["seen"], strict=True):
        check(set(s) == {"title", "question", "id", "tokens", "candidates"})
        proof.append([s["id"], k, b])
        yield s, k, b
    check(
        len(proof) == int(r["n"]) and hashlib.sha256(orjson.dumps(proof)).hexdigest() == ref["sha"]
    )


def addr(s):
    w, ids = original(s)
    ids = np.asarray(ids, dtype="i")
    cs = np.asarray(s["candidates"], "i").reshape(-1, 3)
    a, b = ids.searchsorted(cs[:, :2]).T
    return w, ids, cs, a, b


def scans(weights, scale):
    """Directional fields from strictly earlier and strictly later impulses."""
    decay = math.exp(-1 / scale)
    if len(weights) == 0:
        return weights.copy(), weights.copy()
    left = lfilter([0, decay], [1, -decay], weights)
    right = lfilter([0, decay], [1, -decay], weights[::-1])[::-1]
    return left, right


def segment(v, a, b):
    s = np.empty(len(v) + 1)
    s[0] = 0
    np.cumsum(v, out=s[1:], dtype="d")
    return s[b] - s[a]


def peak(v, a, b):
    """Earliest maximum. Last padded position is a zero sentinel for empty spans."""
    point = np.fromiter(
        (i + v[i:j].argmax() if i < j else len(v) for i, j in zip(a, b, strict=True)),
        int,
        count=len(a),
    )
    return np.r_[v, 0][point], point


def bins(v, width):
    pos = np.arange(len(v))
    return segment(v, np.maximum(0, pos - width + 1), np.minimum(len(v), pos + width))


@lru_cache(maxsize=175000)
def term(word):
    surface = tuple(z.lower() for z in TERM.findall(word))
    return (
        surface,
        tuple(stem(z) for z in surface),
        int(bool(NUMBER.search(word))),
        int(bool(YEAR.search(word))),
        int(bool(NEG.search(word))),
        int(word[0].isupper()),
        int(word in (".", "!", "?")),
        int(word.startswith(("(", "["))),
    )


def interests(s):
    q = [w.lower() for w in TERM.findall(s["question"])]
    q1 = [t for t in q if t not in STOP] or q
    raw = sorted(set(q1))
    title = {stem(t.lower()) for t in TERM.findall(s["title"])}
    terms = sorted(set(map(stem, raw)))
    return q, raw, terms, title


def tokens(w, raw, terms):
    marked = set(raw)
    want = set(terms)
    exact = defaultdict(list)
    postings = defaultdict(list)
    rows = []
    for j, item in enumerate(w):
        a, b, *extra = term(item)
        rows.append(extra)
        for t in a:
            if t in marked:
                exact[t].append(j)
        for t in b:
            if t in want:
                postings[t].append(j)
    return exact, postings, np.asarray(rows, dtype="i").reshape(-1, 6)


def hits(terms, postings, a, b, n, title):
    num = len(a)
    presence = np.zeros(num)
    rarity = np.zeros(num)
    frequency = np.zeros(num)
    density = np.zeros(num)
    tfidf = np.zeros(num)
    missing = np.zeros(num)
    non_title = np.zeros(num)
    weights = np.zeros(n)
    lex = np.zeros(n)
    length = b - a
    penalty = 1.2 * (0.25 + 0.75 * length / max(1e-8, length.mean() if len(a) else 0))
    idf_sum = 0
    for t in terms:
        pos = np.asarray(postings.get(t, []), "i")
        count = pos.searchsorted(b) - pos.searchsorted(a)
        eligible = count > 0
        idf = math.log((num + 1) / (eligible.sum() + 0.5))
        presence += eligible
        rarity += eligible * idf
        frequency += count
        density += count * idf
        tfidf += 2.2 * idf * count / (count + penalty)
        missing += idf * (~eligible)
        special = t not in title
        non_title += eligible * special
        idf_sum += idf
        inv = math.log((n + 1) / (len(pos) + 1)) if len(pos) < n else 0.0
        np.add.at(weights, pos, (0.3 + idf + 0.18 * inv) * (0.4 + 0.6 * special))
        np.add.at(lex, pos, idf)
    return (
        dict(
            presence=presence,
            coverage=presence / max(1, len(terms)),
            rarity=rarity,
            tf=frequency,
            density=density,
            bm25=tfidf,
            missing=missing,
            unique=non_title,
            purity=rarity / max(0.01, idf_sum),
            ratio=frequency / np.maximum(length, 1),
        ),
        weights,
        lex,
    )


def features(s, include_signals=False):
    w, ids, cs, a, b = addr(s)
    q, raw, terms, title = interests(s)
    plain, post, shape = tokens(w, raw, terms)
    n, m = len(w), len(a)
    has = b > a
    length = b - a
    top = cs[:, 2]
    h = np.maximum(length, 1)
    seq = np.arange(m)
    base = {
        "top": top,
        "order": seq,
        "relative": seq / max(1, m),
        "top_order": np.cumsum(top),
        "candidates": m,
        "top_count": top.sum(),
        "words": n,
        "length": length,
        "left": a,
        "left_share": a / max(1, n),
        "ends": n - b,
        "quantity": cs[:, 1] - cs[:, 0],
        "markup": (cs[:, 1] - cs[:, 0]) / h,
        "query": len(q),
        "terms": len(terms),
        "question_title": sum(t in title for t in terms),
        "question_number": int(bool(NUMBER.search(s["question"]))),
        "question_negation": int(bool(NEG.search(s["question"]))),
    }
    for t in sorted(LEAD):
        base["ask_" + t] = int(t in q[:2])
    for name, v in zip(
        ("digits", "years", "negations", "caps", "stops", "brackets"), shape.T, strict=True
    ):
        base[name] = segment(v, a, b)
        base[name + "_rate"] = base[name] / h
    left, values, lex = hits(terms, post, a, b, n, title)
    right, raw_values, _ = hits(raw, plain, a, b, n, {t for t in raw if stem(t) in title})
    base.update(left)
    base.update({"literal_" + k: v for k, v in right.items()})
    impulse = values + 0.5 * raw_values
    yes = np.flatnonzero(impulse > 0)
    first = yes.searchsorted(a)
    last = yes.searchsorted(b)
    present = first != last
    base["matched"] = last - first
    base["first"] = np.where(present, np.r_[yes, 0][first] - a, -1)
    base["last"] = np.where(present, b - np.r_[0, yes][last] - 1, -1)
    base["spread"] = np.where(present, (length - base["first"] - base["last"]) / h, 0)
    base["rare_peak"], _ = peak(lex, a, b)
    # Closest adjacent matched positions in the passage, with repeats retained.
    gap = np.zeros(n)
    if len(yes) > 1:
        gap[yes[1:]] = 1 / np.diff(yes)
    base["near"], _ = peak(gap, np.minimum(b, np.where(present, a + base["first"] + 1, a)), b)
    base["mass"] = segment(impulse, a, b)
    base["mass_per_word"] = base["mass"] / h
    context = {}
    extra = {}
    for k in ("bm25", "coverage", "mass", "top", "length", "unique"):
        v = base[k]
        context["prev_" + k] = np.r_[0, v][seq]
        context["next_" + k] = np.r_[v, 0][seq + 1]
    signals = {}
    bestpoint = None
    for scale in (12, 48):
        start = np.maximum(0, a - scale)
        end = np.minimum(n, b + scale)
        around = bins(impulse, scale)
        value, point = peak(around, a, b)
        if scale == 12:
            bestpoint = point
        z = "_" + str(scale)
        context["before" + z] = segment(impulse, start, a)
        context["after" + z] = segment(impulse, b, end)
        context["box" + z] = value
        context["concentration" + z] = value / (1 + np.log1p(length) / 6)
        context["mean" + z] = segment(around, a, b) / h
        context["where" + z] = np.where(has, (point - a) / h, -1)
        context["at_best" + z] = np.r_[around, 0][bestpoint]
        context["inner" + z] = segment(
            impulse,
            np.minimum(b, np.maximum(a, point - scale + 1)),
            np.minimum(b, point + scale),
        )
        lhs, rhs = scans(impulse, scale)
        for name, v in (
            ("arrive", lhs),
            ("return", rhs),
            ("sum", lhs + impulse + rhs),
            ("both", np.minimum(lhs, rhs)),
        ):
            field = name + z
            maxval, loc = peak(v, a, b)
            extra["peak_" + field] = maxval
            extra["mean_" + field] = segment(v, a, b) / h
            extra["where_" + field] = np.where(has, (loc - a) / h, -1)
            extra["local_" + field] = np.r_[v, 0][bestpoint]
        extra["left" + z] = np.where(has, np.r_[lhs, 0][a], 0)
        extra["right" + z] = np.where(has, np.r_[0, rhs][b], 0)
        if include_signals:
            signals[scale] = (around, lhs, rhs)
    allvars = base | context | extra
    names = tuple(allvars)
    x = np.empty((m, len(names)), np.float32)
    for i, k in enumerate(names):
        x[:, i] = allvars[k]
    check(len(names) == len(base) + len(context) + len(extra) and np.isfinite(x).all())
    coords = np.where(has, bestpoint, -1).astype("i")
    check(((~has) | ((coords >= a) & (coords < b))).all())
    return (
        names,
        (len(base), len(base) + len(context), len(names)),
        x,
        coords,
        (impulse, signals) if include_signals else None,
    )
