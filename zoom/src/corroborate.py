"""Measure where an account loses contact with the words around it in a long source."""

import re
from collections import Counter
from functools import lru_cache

import numpy as np
from scipy.linalg import solve_banded

from .story_signals import STOP
from .support_kernel import kernel

EN = re.compile(r"[^\W_]+(?:['’][a-z]+)?")
ZH = re.compile(r"[\u3400-\u9fff]|[A-Za-z]+|[0-9]+")
CUE = set(
    "no not never nor nobody neither except refuse refuses against instead without nothing untrue only said says one two three four five all none because her his them their before after during always".split()
)
PUNCT = (
    " ",
    "\n",
    '"',
    "“",
    "’",
    "'",
    "-",
    "—",
    ":",
    "：",
    "#",
    "*",
    "(",
    "、",
    "（",
    ".",
    "。",
    "!",
    "！",
    "?",
    "？",
    ",",
    "，",
    ";",
    "；",
    "…",
    "【",
    "《",
)


@lru_cache(maxsize=1)
def english_stemmer():
    from nltk.stem.snowball import EnglishStemmer

    return EnglishStemmer()


@lru_cache(maxsize=250000)
def stem(x):
    return english_stemmer().stem(x) if x.isascii() and len(x) > 3 else x


@lru_cache(maxsize=15)
def lexical(doc, lang):
    if lang not in ("zh", "en"):
        raise ValueError("Check language")
    if lang == "zh":
        v = ZH.findall(doc)
        terms = [a + b for a, b in zip(v, v[1:], strict=False)] if len(v) > 1 else v
        named = [float(any(c in "零一二三四五六七八九十百千万亿两" for c in x)) for x in terms]
    else:
        v = EN.findall(doc)
        terms = [x for x in v if x.lower() not in STOP or x.lower() in CUE]
        named = [float(x[0].isupper()) for x in terms]
    y = [s.lower().replace("’", "'") for s in terms]
    z = [stem(s) for s in y] if lang == "en" else y
    return y, z, named


def shape(doc, lang):
    """Style-only control. No identifiers or learned word vocabulary."""
    n = max(1, len(doc))
    lines = doc.splitlines() or [""]
    units, tokens, named = lexical(doc, lang)
    L = max(1, len(units))
    cnt = Counter(tokens)
    freqs = list(cnt.values()) or [0]
    return np.array(
        [
            lang == "en",
            n,
            len(lines),
            len(units),
            np.mean(list(map(len, lines))),
            np.std(list(map(len, lines))),
            sum(x.startswith("-") for x in lines) / len(lines),
            len(units) / n,
            len(cnt) / L,
            len(set(units)) / L,
            sum(named) / L,
            max(freqs) / L,
            sum(x == 1 for x in freqs) / L,
            sum(x >= 4 for x in freqs) / L,
            sum(x * x for x in freqs) / L / L,
            sum(c.isdigit() for c in doc) / n,
            sum(c.isupper() for c in doc) / n,
            *[doc.count(x) / n for x in PUNCT],
            *[float(doc.strip().endswith(s)) for s in [".", "。", '"', "”"]],
        ],
        "f",
    )


def coded(origin, summary):
    ids = {}
    a = np.fromiter((ids.setdefault(t, len(ids)) for t in origin), dtype="i", count=len(origin))
    b = np.fromiter((ids.setdefault(t, len(ids)) for t in summary), dtype="i", count=len(summary))
    return a, b


def moving(x, radius):
    n = len(x)
    s = np.r_[np.zeros((1, x.shape[1])), x.cumsum(0)]
    lo = np.maximum(np.arange(n) - radius, 0)
    hi = np.minimum(np.arange(n) + radius + 1, n)
    return (s[hi] - s[lo]) / (hi - lo)[:, None]


def relax(x, strength):
    """Exact equilibrium for the reflecting line with unit fidelity and uniform conductance."""
    if strength < 0 or not np.isfinite(strength):
        raise ValueError("Expected finite nonnegative strength")
    if len(x) <= 1 or strength == 0:
        return x.copy()
    bands = np.full((3, len(x)), -strength, float)
    bands[1] = 1 + strength * 2
    bands[1, [0, -1]] = 1 + strength
    return solve_banded((1, 1), bands, x, check_finite=False)


def extremes(x):
    q = np.quantile(x, [0, 0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98, 1], axis=0)
    return np.vstack([x.mean(0), x.std(0), q]).ravel()


def detail(x):
    return np.r_[x.min(0), x.max(0), x.std(0)]


def profile(source, draft, lang):
    original, seq, _ = lexical(source, lang)
    y, tokens, named = lexical(draft, lang)
    if not tokens:
        tokens = y = [""]
        named = [0.0]
    a, b = coded(seq, tokens)
    support = kernel().profile(a, b, 8).astype(float)
    names = np.array(named) > 0
    count = Counter(original)
    c = Counter(y)
    digits = np.array([any(z.isdigit() for z in v) for v in y])
    seen = np.array([bool(count[v]) for v in y])
    repeats = np.array([c[v] > 1 for v in y])
    term = np.array([count[v] for v in y])
    features = np.column_stack(
        [
            support,
            seen,
            np.log1p(term),
            term / max(1, len(seq)),
            support[:, 0] - seen,
            ~seen & names,
            ~seen & digits,
            ~seen & repeats,
            (support[:, 21] >= 2),
            (support[:, 21] >= 3),
            (support[:, 21] >= 4),
            (support[:, 21] >= 7),
            support[:, 8] - support[:, 10],
        ]
    )
    selected = [np.zeros(1 + features.shape[1]) for _ in range(5)]
    for i, mask in enumerate([names, digits, repeats, ~repeats, term == 1]):
        if mask.any():
            selected[i] = np.r_[mask.mean(), features[mask].mean(0)]
    independent = np.r_[extremes(features), *selected]
    raw = features[:, [0, 2, 4, 5, 6, 8, 11, 12, 13, 14, 15, 19, 21, 22, 25, 26, 27, 28, 30, 33]]
    smooth = []
    simple = []
    for r in (2, 6, 16):
        for result, transform in ((smooth, relax(raw, r * r)), (simple, moving(raw, 2 * r))):
            result.extend([detail(transform), detail(raw - transform)])
    return dict(
        local=independent,
        flow=np.hstack(smooth),
        scan=np.hstack(simple),
        mass=np.array(
            [
                seen.mean(),
                support[:, 0].mean(),
                support[:, 12].mean(),
                (support[:, 21] >= 2).mean(),
                (support[:, 21] >= 4).mean(),
            ]
        ),
    )
