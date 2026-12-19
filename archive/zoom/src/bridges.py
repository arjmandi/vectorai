"""Small-pool link and coverage features. Only the request and candidates are input."""

import math
import re
import unicodedata
from collections import Counter

import numpy as np
from rapidfuzz.distance import LCSseq

WORD = re.compile(r"[^\W_]+", re.UNICODE)
TAG = re.compile(r"\s*\([^)]*\)\s*$")
STOP = set(
    "who is was of or were called a and in an by to for as that be this its name on do did does which what where when the are have has had same from than at during how about with can would will also known it there their into he she first his her then whose film book author both two other s".split()
)


def norm(s):
    return unicodedata.normalize("NFKC", s).casefold()


def terms(s):
    return WORD.findall(norm(s))


def ngrams(seq, n):
    return set(zip(*(seq[k:] for k in range(n)), strict=False))


def ratio(a, b):
    return a / max(b, 1)


def pair_indices(n):
    return np.array(np.triu_indices(n, 1)).T


def overlaps(a, b):
    v = len(a & b)
    return [v, ratio(v, len(a)), ratio(v, len(b)), ratio(v, len(a | b))]


def features(question, titles, bodies):
    """The pair potential is symmetric in its two members. No answer metadata."""
    n = len(titles)
    q = terms(question)
    qw = set(q)
    useful = qw - STOP
    qbig = ngrams(q, 2)
    qtri = ngrams(q, 3)
    qstring = " " + " ".join(q) + " "
    qcaps = {norm(t) for t in WORD.findall(question) if t[0].isupper()} - STOP
    titlewords = [terms(t) for t in titles]
    aliases = [terms(TAG.sub("", t)) for t in titles]
    titlesets = [set(x) - STOP or set(x) for x in aliases]
    bodywords = [terms(t) for t in bodies]
    bodies_only = [set(s) for s in bodywords]
    sets = [set(t + s) for t, s in zip(titlewords, bodywords, strict=True)]
    names = [" " + " ".join(t) + " " for t in aliases]
    bodystrings = [" " + " ".join(t) + " " for t in bodywords]
    caps = [{norm(t) for t in WORD.findall(s) if t[0].isupper()} - STOP for s in bodies]
    freq = Counter(w for row in sets for w in row)
    mass = {w: math.log((n + 1) / (freq[w] + 0.5)) for w in qw}
    lens = [len(a) + len(b) for a, b in zip(titlewords, bodywords, strict=True)]
    mean = sum(lens) / n
    directions = np.zeros((n, n, 9), "f")
    for i, t in enumerate(titlesets):
        name = names[i]
        for j, s in enumerate(bodies_only):
            if i == j:
                continue
            pos = bodystrings[j].find(name)
            aligned = t & s
            directions[i, j] = [
                float(pos >= 0),
                float(pos >= 0 and pos < 120),
                bodystrings[j].count(name),
                len(aligned),
                ratio(len(aligned), len(t)),
                len(aligned - STOP - qw),
                ratio(len(aligned - qw), len(t - qw)),
                float(bool(t) and t <= caps[j]),
                len(t & sets[j] - qw),
            ]
    out = []
    matches = []
    for i, (t, b) in enumerate(zip(titlewords, bodywords, strict=True)):
        f = t + b
        tf = Counter(f)
        matched = sets[i] & qw
        exact = matched - STOP
        bm = sum(
            mass[w] * tf[w] * 2.2 / (tf[w] + 1.2 * (0.25 + 0.75 * lens[i] / max(1, mean)))
            for w in sorted(matched)
        )
        title_hit = titlesets[i] & useful
        lcs = LCSseq.similarity(q, f)
        pair = qbig & ngrams(f, 2)
        triple = qtri & ngrams(f, 3)
        matches.append((matched, exact, pair, title_hit))
        f0 = [
            bm,
            len(q),
            len(useful),
            len(t),
            len(b),
            len(titlesets[i]),
            len(caps[i]),
            float(names[i] in qstring),
            float(" " + " ".join(t) + " " in qstring),
            qstring.find(names[i]),
            float(" or " in qstring),
            float(" both " in qstring),
            *overlaps(qw, sets[i]),
            *overlaps(useful, sets[i]),
            *overlaps(qw, set(t)),
            *overlaps(titlesets[i], useful),
            *overlaps(qcaps, caps[i]),
            *overlaps(useful, set(b[:20])),
            len(pair),
            len(triple),
            lcs,
            ratio(lcs, len(q)),
            sum(mass[w] for w in sorted(exact)),
            sum(mass[w] for w in sorted(title_hit)),
            len(set(q) & set(t) & set(b)),
            sum(tf[w] for w in useful),
            len(qbig & ngrams(t, 2)),
            len(qtri & ngrams(t, 3)),
            len(qcaps & titlesets[i]),
        ]
        out.append(f0)
    node = np.array(out, "f")
    # Add relative ranks without dependence on the source's original order.
    z = node[:, [0, 16, 24, 36, 37, 38, 40, 41]]
    rel = (z - z.mean(0)) / np.maximum(z.std(0), 0.001)
    node = np.column_stack([node, rel])
    ij = pair_indices(n)
    cover = []
    for i, j in ij:
        a, b, c, d = matches[i]
        w, x, y, z = matches[j]
        cover.append(
            [
                len(a | w),
                len(b | x),
                len(c | y),
                len(d | z),
                len(b & x),
                min(len(b - x), len(x - b)),
                max(len(b - x), len(x - b)),
                len(useful - (b | x)),
                sum(mass[t] for t in sorted(b | x)),
                len(qcaps & (caps[i] | caps[j])),
                len((caps[i] & caps[j]) - qw),
                len((sets[i] & sets[j]) - qw - STOP),
                *overlaps(titlesets[i], titlesets[j])[:1],
                len(titlesets[i] ^ titlesets[j]),
                len(sets[i] | sets[j]),
            ]
        )
    a, b = ij.T
    i, j = directions[a, b], directions[b, a]
    links = np.column_stack(
        [
            np.maximum(i, j),
            np.minimum(i, j),
            np.maximum(directions.sum(1)[a], directions.sum(1)[b]),
            np.minimum(directions.sum(1)[a], directions.sum(1)[b]),
            np.maximum(directions.sum(0)[a], directions.sum(0)[b]),
            np.minimum(directions.sum(0)[a], directions.sum(0)[b]),
        ]
    )
    pair = np.column_stack(
        [np.minimum(node[a], node[b]), np.maximum(node[a], node[b]), cover]
    ).astype("f")
    return node, pair, links, ij
