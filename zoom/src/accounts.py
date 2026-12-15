"""Document-only encoder for nested, literal views. No metadata or target enters the encoder."""

import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .level_batch import compile_field

WORDS = re.compile(r"[a-z0-9]+")
ABBR = set(
    """u.s u.s.c u.s.c.a n.d s.d e.d w.d d.c ed sd nd wd d.j m.d p.l a.d
v vs no mr mrs dr prof hon jr ms inc ltd co assn dep't judge's sr dept approx vol
a.m p.m i.e e.g cf rev st subd nos feb jan sept oct aug mar dec nov apr jun jul
cir cal calif pa md ny n.y conn mass neb la fla wis ill tex va mich ind mo""".split()
)
ROLES = [
    r"(?:filed|sued|brought|filing|initiated|suit|lawsuit|complaint)",
    r"(?:class|actions?|certif\w*|injunction|relief)",
    r"(?:represent\w*|lawyer\w*|attorneys?|counsel|aclu|law)",
    r"(?:alleg\w*|claim\w*|argu\w*|contend\w*|challeng\w*)",
    r"(?:violat\w*|discriminat\w*|rights?|amendment|unconstitutional|constitution\w*)",
    r"(?:acts?|statute|title|section|code|policy|policies|under|pursuant)",
    r"(?:plaintiff\w*|defendant\w*|parties|individuals|organization\w*|against)",
    r"(?:court|district|judge|state|county|city|government|federal)",
    r"(?:sought|asked|wanted|requests?|requested|declar\w*|damages|fees)",
    r"(?:grant\w*|approv\w*|rul\w*|held|conclud\w*|upheld|find\w*|found|order\w*)",
    r"(?:den\w*|reject\w*|dismiss\w*|struck|vacat\w*|revers\w*|los\w*)",
    r"(?:appeal\w*|circuit|supreme|review|motion\w*|proceed\w*|litigation)",
    r"(?:settle\w*|agreement\w*|negotiat\w*|resolution|consent|decree|pay\w*|paid)",
    r"(?:ongoing|closed|pending|active|remains|open|terminated|end\w*|expired|concluded)",
    r"(?:final\w*|ultimately|judgment|prevail\w*|outcome|victory|won|lost)",
    r"(?:not|no|never|neither|without|nobody|none|denied|unable|failed)",
    r"(?:but|however|although|still|except\w*|instead|unless|despite|only)",
    r"(?:this|that|there|its|they|he|she|these|it|their|his|her)",
]
PATTERNS = [re.compile(r"\b" + s + r"\b", re.I) for s in ROLES]
MONTH = re.compile(
    r"\b(?:jan\w*|feb\w*|mar\w*|apr\w*|may|jun\w*|jul\w*|aug\w*|sep\w*|oct\w*|nov\w*|dec\w*)\b",
    re.I,
)
DATE = re.compile(r"\b(?:18|19|20)[0-9]{2}\b")


@lru_cache(maxsize=1)
def tokenizer():
    from nltk.tokenize.punkt import PunktParameters, PunktSentenceTokenizer

    parameters = PunktParameters()
    parameters.abbrev_types = ABBR
    return PunktSentenceTokenizer(parameters)


@dataclass(frozen=True)
class Account:
    body: str
    pieces: tuple
    spans: tuple
    words: np.ndarray
    norm: tuple
    paragraph: np.ndarray

    @classmethod
    def parse(cls, body):
        pieces, spans, paragraph = [], [], []
        for p, m in enumerate(re.finditer(r"[^\n\r]+", body)):
            if not m.group().strip():
                continue
            # Keep entire whitespace words including punctuation that Punkt may realign.
            previous = m.start()
            ends = [m.start() + b for _, b in tokenizer().span_tokenize(m.group())]
            for boundary in [*ends, m.end()]:
                if boundary != m.end() and not body[boundary].isspace():
                    continue
                start = previous
                previous = end = boundary
                while start < end and body[start].isspace():
                    start += 1
                while end > start and body[end - 1].isspace():
                    end -= 1
                if end <= start:
                    continue
                pieces.append(body[start:end])
                spans.append((start, end))
                paragraph.append(p)
        if not spans:
            raise ValueError("Empty account")
        norm = tuple(tuple(WORDS.findall(s.lower())) for s in pieces)
        words = np.array([len(s.split()) for s in pieces], int)
        if " ".join(" ".join(pieces).split()) != " ".join(body.split()):
            raise ValueError("Unexpected gap in sentence boundaries")
        return cls(body, tuple(pieces), tuple(spans), words, norm, np.array(paragraph, int))

    def show(self, selected):
        if tuple(sorted(set(selected))) != tuple(selected) or any(
            i < 0 or i >= len(self.words) for i in selected
        ):
            raise ValueError("Invalid address sequence")
        return " ".join(self.pieces[i] for i in selected)


def lexical(doc):
    bag = [Counter(x) for x in doc.norm]
    df = Counter(x for d in bag for x in d)
    vec = []
    for d in bag:
        v = {
            x: (1 + np.log(count)) * (np.log((len(bag) + 1) / (1 + df[x])) + 0.25)
            for x, count in d.items()
        }
        norm = np.sqrt(sum(y * y for y in v.values())) or 1
        vec.append({k: f / norm for k, f in v.items()})
    overall = Counter()
    for v in vec:
        overall.update(v)

    def dot(x, y):
        return sum(f * y.get(k, 0) for k, f in x.items())

    stats = []
    for i, v in enumerate(vec):
        prev = vec[max(i - 1, 0)]
        after = vec[min(i + 1, len(vec) - 1)]
        stats.append(
            [
                dot(v, overall) / len(vec),
                dot(v, vec[0]),
                dot(v, vec[-1]),
                dot(v, prev),
                dot(v, after),
                dot(v, vec[min(1, len(vec) - 1)]),
                len(v),
                len(v) / doc.words[i],
                sum(df[k] == 1 for k in v),
                sum(df[k] >= 3 for k in v),
                sum(df[k] for k in v) / max(len(v), 1),
            ]
        )
    return np.array(stats, float)


def features(doc):
    words = doc.words
    n = len(words)
    pos = np.arange(n)
    para = doc.paragraph
    start = np.r_[0, np.cumsum(words[:-1])]
    end = words.sum() - start - words
    size = np.array([len(v) for v in doc.norm])
    x = np.stack(
        [
            pos,
            n - 1 - pos,
            pos / n,
            (n - 1 - pos) / n,
            n + pos * 0,
            start,
            end,
            start / words.sum(),
            end / words.sum(),
            words,
            words / words.sum(),
            size,
            size / words,
            para,
            para[-1] - para,
            para / float(max(para[-1], 1)),
            np.r_[True, para[1:] != para[:-1]],
            np.r_[para[1:] != para[:-1], True],
            words.sum() + 0 * pos,
        ],
        1,
    )
    roles = []
    for s in doc.pieces:
        dates = list(map(int, DATE.findall(s)))
        v = [
            len(dates),
            min(dates, default=0),
            max(dates, default=0),
            len(MONTH.findall(s)),
            len(re.findall(r"\b[0-9]+\b", s)),
            len(re.findall(r"\b[A-Z][a-z]+", s)),
            len(re.findall(r"\b[A-Z]{2,}", s)),
            s.count(","),
            s.count("."),
            s.count("("),
            s.count("-"),
            s.count("§"),
            s.count("$"),
            s.count("%"),
            bool(re.search(r"^(?:on|in|by|as of)\b", s, re.I)),
            bool(re.search(r"^(?:the|a|an)\b", s, re.I)),
            bool(re.search(r"^(?:she|he|it|this|they|these|their)\b", s, re.I)),
            len(s),
            len(s) / len(s.split()),
        ]
        frequencies = [len(p.findall(s)) for p in PATTERNS]
        roles.append([*v, *frequencies])
    raw = np.array(roles, float)
    y = np.column_stack([x, lexical(doc), raw])
    prev = np.vstack([np.zeros(y.shape[1]), y[:-1]])
    after = np.vstack([y[1:], np.zeros(y.shape[1])])
    run = np.cumsum(raw, axis=0)
    return np.column_stack(
        [y, prev, after, run - raw, run[-1] - run, raw / (1.0 + run[-1])]
    ).astype("f")


def field(cost, base, links, required=()):
    """Contract any required sites. Incident links become additional unaries."""
    c, b, g = map(lambda x: np.asarray(x, float), (cost, base, links))
    n = len(c)
    if (
        n == 0
        or c.shape != (n,)
        or b.shape != c.shape
        or g.shape != (n - 1,)
        or (c <= 0).any()
        or (g < 0).any()
    ):
        raise ValueError("Invalid field shape or sign")
    if not all(np.isfinite(v).all() for v in (c, b, g)) or any(i < 0 or i >= n for i in required):
        raise ValueError("Invalid field input")
    free = np.ones(n, bool)
    free[list(required)] = False
    rank = np.full(n, np.inf)
    if not free.any():
        return rank
    h = b.copy()
    h[1:] += g * ~free[:-1]
    h[:-1] += g * ~free[1:]
    ix = np.cumsum(free) - 1
    keep = free[:-1] & free[1:] & (g > 0)
    if not keep.any():
        rank[free] = h[free] / c[free]
        return rank
    i = ix[:-1][keep].astype("i")
    rank[free], _ = compile_field(
        c[free], [0, int(free.sum())], i, i + 2, g[keep], [0, len(i)], unary=h[free]
    )
    return rank


def objective(mask, unary, link):
    return float(unary[mask].sum() + link[mask[:-1] & mask[1:]].sum())


def best_ratio(cost, level, offset, credit=0.0):
    """Maximum attainable benefit/(offset+cost) for a contracted nonnegative field."""
    c, u = np.asarray(cost, float), np.asarray(level, float)
    use = np.isfinite(u)
    if (
        not np.isfinite(offset)
        or offset <= 0
        or not np.isfinite(credit)
        or credit < 0
        or (c <= 0).any()
    ):
        raise ValueError("Invalid denominator or credit")
    order = np.flatnonzero(use)
    order = order[np.argsort(-u[order], kind="stable")]
    value = np.r_[credit, credit + np.cumsum(c[order] * u[order])]
    amount = np.r_[offset, offset + np.cumsum(c[order])]
    return float(np.max(value / amount))


def choose(words, level, cap, threshold=0.0, required=(), limit=None):
    """Budget-limited display. Preserve earlier sites, skipping unaffordable additions."""
    chosen = set(required)
    tally = int(sum(words[i] for i in chosen))
    if tally > cap:
        raise ValueError("First view exceeds next cap")
    for i in np.argsort(-np.asarray(level), kind="stable"):
        if i in chosen or level[i] <= threshold:
            continue
        if limit is not None and len(chosen) >= limit:
            break
        if words[i] + tally <= cap:
            tally += int(words[i])
            chosen.add(int(i))
    return tuple(sorted(chosen))
