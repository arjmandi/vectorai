"""Learn where an answer-bearing sentence might be inside a proposed source."""

import math
import re
from collections import Counter
from functools import cached_property

import numpy as np
from scipy.special import softmax

from .finish_segments import Paragraph
from .fragments import decode

TERM = re.compile(r"\w+(?:['’]\w+)?", re.UNICODE)
COMMON = frozenset(
    """
a an the this these that those near and with by at on for of if from to as their
his her its about she he it we they were been is are be have has do was had did
according who which how what whom where when why passage question paragraph given
in into would could does can some i you them they him my me your us our
""".split()
)
SCOPE = frozenset(
    "no nor never not without except only unless but before after until cannot neither none".split()
)
SPEAK = frozenset("asked said cried answered replied went thought shouted called".split())
OPENERS = frozenset(
    "he she it this they him her them and but then now his their there so as".split()
)


def stem(x):
    a = x.lower().replace("’", "'").removesuffix("'s")
    if len(a) >= 5 and a.endswith("s") and not a.endswith(("ss", "is", "us")):
        return a[:-1]
    return a


def split(text):
    return [stem(x) for x in TERM.findall(text)]


def content(text):
    return {x for x in split(text) if x not in COMMON and x}


def target(v, prompt, answer):
    """Private training signal only. Count each non-query answer term once."""
    desired = content(answer) - content(prompt)
    portions = [desired & content(s) for s in v.content]
    count = Counter(k for t in portions for k in t)
    if not count:
        return None
    weight = {k: math.log1p(len(k)) / t for k, t in count.items()}
    y = np.array([math.fsum(weight[k] for k in sorted(t)) for t in portions], "d")
    return y / y.sum()


def scoped(words):
    return [u for u in words if u in SCOPE or u.endswith("n't")]


def features(v, q, broad):
    """Rows are exact candidate sentences. Broad contains only local, unlabelled similarities."""
    if len(broad) != len(v.words) or not np.isfinite(broad).all():
        raise ValueError("Check number of sentence inputs")
    requested = content(q)
    qlist = split(q)
    named = {stem(x) for x in TERM.findall(q) if x.istitle()}
    phrases = set(zip(qlist[:-1], qlist[1:], strict=True))
    piece = []
    lexical = []
    offset = 0
    size = sum(v.words)
    count = len(v.words)
    rows = [TERM.findall(line) for line in v.content]
    terms = [list(map(stem, m)) for m in rows]
    frequency = Counter(u for t in terms for u in set(t))
    first = qlist[0] if qlist else ""
    cues = [float(first == w) for w in ("who", "what", "how", "why", "where", "when", "which")]
    for j, (text, cost, raw, t) in enumerate(zip(v.content, v.words, rows, terms, strict=True)):
        local = set(t) - COMMON
        shared = requested & local
        unusual = math.fsum((math.log1p(len(a)) / frequency[a]) for a in sorted(shared))
        caps = {stem(w) for w in raw if w.istitle()}
        others = local - requested
        shared_count = len(shared)
        pair = len(phrases & set(zip(t[:-1], t[1:], strict=True)))
        indicator = float((t[0] if t else "") in OPENERS)
        lex = unusual + 0.9 * pair + 0.25 * shared_count
        lexical.append(lex)
        piece.append(
            [
                math.log(cost),
                math.log(size),
                math.log(count),
                j,
                min(6, count - j - 1),
                j / max(count - 1, 1),
                offset / size,
                cost / size,
                j == 0,
                j + 1 == count,
                len(caps),
                len(caps - named),
                len(caps & named),
                len(others),
                len(local),
                len(named),
                len(qlist),
                len(requested),
                sum(w.isnumeric() for w in t),
                len(scoped(t)),
                len(SPEAK & set(t)),
                indicator,
                text.count("?"),
                text.count("!"),
                text.count("“") + text.count("”") + text.count('"'),
                text.count(","),
                shared_count,
                shared_count / max(1, len(requested)),
                shared_count / max(1, len(local)),
                pair,
                unusual,
                lex,
                lex / math.sqrt(cost),
                float(shared_count > 0),
                *cues,
                *broad[j],
            ]
        )
        offset += cost
    a = np.asarray(piece, "f")
    selected = a[:, [0, 10, 19, 21, 26, 29, 30, 31, 32, -1, -2, -3, -4, -5, -6]]
    lower = np.vstack([np.zeros_like(selected[:1]), selected[:-1]])
    upper = np.vstack([selected[1:], np.zeros_like(selected[:1])])
    center = selected - selected.mean(0)
    top = selected - selected.max(0)
    stretch = center / (0.01 + selected.std(0))
    return np.column_stack([a, lower, upper, top, center, stretch]), np.array(lexical)


class Bank:
    """Same BGE query views and packed 24-word units used to propose book addresses."""

    def __init__(self, x, stage, base):
        self.x = x
        self.documents = {}
        with np.load(stage) as v:
            self.ptr = v["ptr"]
            self.ends = v["ends"]
            self.short = decode(v["code"], v["scale"])
            self.ref = v["ref"]
            self.parts = v["q"]
        with np.load(base) as v:
            self.long = v["q"].astype("f")
        if len(x["docs"]) + 1 != len(self.ptr) or len(self.long) != len(x["questions"]):
            raise ValueError("Input alignment")

    def get(self, i, k):
        if k not in self.documents:
            self.documents[k] = Paragraph.from_text(self.x["docs"][k])
        v = self.documents[k]
        source = slice(self.ptr[k], self.ptr[k + 1])
        q = np.vstack((self.long[i], self.parts[self.ref[i] : self.ref[i + 1]]))
        dots = self.short[source] @ q.T
        start, end = self.ends[source].T
        edges = np.cumsum([0, *v.words])
        if start[0] != 0 or end[-1] != edges[-1] or not np.array_equal(start[1:], end[:-1]):
            raise ValueError("Incompatible word offsets")
        weight = np.maximum(
            0, np.minimum(end, edges[1:, None]) - np.maximum(start, edges[:-1, None])
        )
        average = (weight @ dots) / np.array(v.words)[:, None]
        visible = np.where(weight[:, :, None] > 0, dots, -np.inf).max(1)
        signals = np.column_stack(
            [
                average[:, 0],
                average[:, 1:].mean(1),
                average[:, 1:].max(1),
                visible[:, 0],
                visible[:, 1:].mean(1),
                visible[:, 1:].max(1),
            ]
        )
        data, overlap = features(v, self.x["questions"][i], signals)
        return v, data, overlap, signals[:, 0]


class Attention:
    def __init__(self, file):
        with np.load(file) as h:
            self.params = dict(h)

    @cached_property
    def width(self):
        return len(self.params["mean"])

    def values(self, raw):
        p = self.params
        a = np.asarray(raw, "f")
        if a.ndim != 2 or a.shape[1] != self.width or not np.isfinite(a).all():
            raise ValueError("Incorrect feature matrix")
        x = ((a - p["mean"]) / p["sd"]).clip(-5.0, 5.0)
        h = np.tanh(x @ p["linear"] + p["bias"])
        return (h @ p["out"]).ravel()


def probs(name, words, score, overlap, cosine):
    n = np.asarray(words)
    if n.ndim != 1 or not len(n) or n.min() < 1:
        raise ValueError("Empty segment")
    base = np.log(n)
    if name == "length":
        z = base
    elif name == "lexical":
        z = np.log(0.15 * n / n.sum() + overlap)
    elif name == "dense":
        z = 0.45 * base + cosine / 0.06
    else:
        z = base + score
        if name == "permuted":
            z = np.roll(z, max(1, len(n) // 2))
        elif name == "sharp":
            z = 1.6 * z
        elif name == "soft":
            z = 0.65 * z
        elif name not in ("attention", "neighbor"):
            raise ValueError("Unknown attention source")
    weight = softmax(z)
    if name == "neighbor":
        before = np.r_[weight[1:], 0.0]
        after = np.r_[0.0, weight[:-1]]
        weight = 0.7 * weight + 0.18 * before + 0.12 * after
        weight /= weight.sum()
    return weight
