"""Choose an opening sentence using only the current article and optional training text."""

import math
import re
from dataclasses import dataclass

import numpy as np

from .fact_labels import bare
from .follow import views
from .redline import Map
from .two_coordinates import visible
from .two_titles import PARENS, terms

WIDTH = 4
MODES = ("signature", "content", "literal", "combined")
GUARD = re.compile(
    r"\b(?:amended|amendment|formerly misattributed|correction|corrected|erroneously|erratum|"
    r"incorrect|inaccurate|instead of|no longer|replaced by|retracted|retraction|revised|"
    r"superseded|update|updated|was wrong)\b",
    re.I,
)


def starts(lines):
    end = min(WIDTH, len(lines))
    for j in range(end):
        if j > 0 and GUARD.search(lines[j - 1]):
            break
        if lines[j].strip():
            yield j


def signature(name, lines, registry):
    """0 protects a complete or ambiguous match. None means no matched signature."""
    options = registry.get(name)
    if not options:
        return None
    text = visible("".join(lines))
    pos = 0
    hits = []
    for j in range(min(WIDTH, len(lines))):
        if text[pos:] and text[pos:] in options:
            hits.append(j)
        pos += len(visible(lines[j]))
    if not hits:
        return None
    if len(hits) != 1 or hits[0] not in starts(lines):
        return 0
    return hits[0]


def literal(name, lines):
    entity = PARENS.sub("", name).strip().casefold()
    if not entity:
        return 0
    for j in starts(lines):
        where = lines[j].casefold().find(entity)
        if 0 <= where <= 16:
            return j
    return 0


def cues(name, text):
    """No literal title, subject class, label, questions, IDs or article position as features."""
    t = bare(name).split()
    words = list(terms(text))[:60]
    if not t:
        t = [""]
    toks = set(t)
    overlap = set(words).intersection(toks)
    n = len(toks)
    prefix = 0
    for a, b in zip(t, words, strict=False):
        if a != b:
            break
        prefix += 1
    s = " " + " ".join(words) + " "
    phrase = " " + " ".join(t) + " "
    position = s.find(phrase)
    at = [i for i, v in enumerate(words) if v in toks]
    keys = [len(t), len(words), len(text), len(overlap), len(overlap) / n]
    keys.extend(
        [
            prefix,
            prefix / len(t),
            position if position >= 0 else 1000,
            int(position == 0),
            at[0] if at else 1000,
            int(t[0] in words),
            int(t[-1] in words),
            int(bool(words) and words[0] in toks),
            int(" (" in text),
            int(")" in text),
            int("–" in text or "—" in text),
            int("born" in words),
            int(text.startswith(" ")),
            int(bool(re.search(r"\b(?:1[0-9]|20)[0-9][0-9]\b", text))),
            int(bool({"is", "are", "was", "were"}.intersection(words[:15]))),
            sum(w[:1].isupper() for w in text.split()[:5]),
        ]
    )
    for k in (3, 8, 16):
        keys.extend([len(toks.intersection(words[:k])) / n, int(t[-1] in words[:k])])
    return keys


@dataclass(frozen=True)
class Penalty:
    skip: float
    unit: float

    def __post_init__(self):
        if not (
            math.isfinite(self.skip) and math.isfinite(self.unit) and min(self.skip, self.unit) >= 0
        ):
            raise ValueError("Check prior")

    def decide(self, values):
        if len(values) != WIDTH or any(math.isnan(x) or x == math.inf for x in values):
            raise ValueError("Check scores")
        score = [x - self.skip * (j > 0) - self.unit * j for j, x in enumerate(values)]
        return max(range(WIDTH), key=score.__getitem__)


def logits(net, articles):
    """A missing or explicitly protected candidate cannot win."""
    x = []
    ids = []
    out = np.full((len(articles), WIDTH), -np.inf)
    for k, (name, lines) in enumerate(articles):
        for j in starts(lines):
            ids.append(k * WIDTH + j)
            x.append(cues(name, lines[j]))
    if x:
        scores = np.asarray(
            net.predict(np.asarray(x, "f"), prediction_type="RawFormulaVal", thread_count=1)
        )
        if not np.isfinite(scores).all() or scores.shape != (len(x),):
            raise ArithmeticError("Invalid lead scores")
        out.ravel()[ids] = scores
    return out


def resolve(title, lines, registry, candidate):
    if candidate != 0 and candidate not in starts(lines):
        raise ValueError("Protected start")
    prior = signature(title, lines, registry)
    return dict(
        signature=prior or 0,
        content=candidate,
        literal=literal(title, lines),
        combined=prior if prior is not None else candidate,
    )


@dataclass
class Proposal:
    current: dict
    offsets: tuple

    def __post_init__(self):
        if len(self.current) != len(self.offsets):
            raise ValueError("Each article needs exactly one start")
        for lines, d in zip(self.current.values(), self.offsets, strict=True):
            if type(d) is not int or (d != 0 and d not in starts(lines)):
                raise ValueError("Invalid prefix operation")

    def shortened(self):
        return {
            t: lines[d:] for (t, lines), d in zip(self.current.items(), self.offsets, strict=True)
        }

    def inputs(self, question):
        return dict(question=question, context=tuple(self.shortened().items()), supporting_facts=[])

    def verify(self, reply):
        m = Map.from_versions(self.shortened(), self.current)
        # Empty distractors never carry a quote. They must be preserved verbatim.
        for t, d in zip(self.current, self.offsets, strict=True):
            if m.shifts[t] != d and not (
                d == 0 and m.old[t] == m.new[t] and not any(s.strip() for s in m.new[t])
            ):
                raise ValueError("Unverified suffix")
        return m.proof(reply)


def prepare(questions, net, registry, tariff):
    books = [views(q) for q in questions]
    articles = list(dict.fromkeys(v for book in books for v in book.items()))
    rows = logits(net, articles)
    by_source = {
        a: resolve(*a, registry, tariff.decide(v) if tariff else literal(*a))
        for a, v in zip(articles, rows, strict=True)
    }
    for book in books:
        yield {
            mode: Proposal(book, tuple(by_source[z][mode] for z in book.items())) for mode in MODES
        }
