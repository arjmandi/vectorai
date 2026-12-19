"""Features of the text supplied to a 2Wiki question. No answer-bearing fields."""

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

PARENS = re.compile(r"\s*\([^()]{1,90}\)\s*$")
WORDS = re.compile(r"[^\W_]+")
STOP = set(
    "the a an as at of on in are is was did and or both have had a with it to this which this"
    " country from when where how who what film director two earlier first last more later and"
    " place date their his her its s by they for than same does do whose born died been be".split()
)
CUES = (
    "director",
    "film",
    "performer",
    "song",
    "writer",
    "author",
    "producer",
    "composer",
    "play",
    "work",
    "role",
    "national",
    "citizen",
    "country",
    "located",
    "place",
    "born",
    "birth",
    "die",
    "death",
    "date",
    "where",
    "when",
    "who",
    "father",
    "mother",
    "parent",
    "child",
    "paternal",
    "maternal",
    "grand",
    "spouse",
    "wife",
    "husband",
    "marri",
    "release",
    "earlier",
    "later",
    "both",
    "same",
    "older",
    "younger",
    " or ",
    " and ",
    "which",
    "hospital",
    "university",
    "city",
    "town",
    "village",
    "school",
    "river",
    "lake",
    "district",
)


def basic(text):
    if not text.isascii():
        text = unicodedata.normalize("NFKD", text)
        text = "".join(c for c in text if not unicodedata.combining(c))
    return text.lower()


def terms(text):
    return tuple(WORDS.findall(basic(text)))


def normalized(text):
    return " " + " ".join(terms(text)) + " "


def ratio(a, b):
    return len(a.intersection(b)) / max(1, len(a))


@dataclass(frozen=True)
class Body:
    text: str
    dense: str
    labels: frozenset
    rich: frozenset
    first: str
    sentences: tuple


@lru_cache(maxsize=24000)
def article(sentences):
    s = tuple(normalized(t) for t in sentences)
    joined = " ".join(t.strip() for t in s)
    vocab = frozenset(joined.split())
    return Body(
        " " + joined + " ", joined.replace(" ", ""), vocab, vocab - STOP, s[0] if s else "", s
    )


@dataclass(frozen=True)
class Name:
    raw: str
    full: str
    main: str
    key: str
    alias: str
    words: frozenset
    chosen: frozenset
    head: str
    last: str
    counts: int


@lru_cache(maxsize=40000)
def title(text):
    full = normalized(text)
    main = normalized(PARENS.sub("", text))
    words = main.split()
    vocab = frozenset(words)
    return Name(
        text.lower(),
        full,
        main,
        full.replace(" ", ""),
        main.replace(" ", ""),
        vocab,
        vocab - STOP,
        words[0] if words else "",
        words[-1] if words else "",
        len(words),
    )


def link(source, target):
    """Directed title mention features, including cheap signals for ambiguous aliases."""
    total = target.words
    signal = target.chosen
    count = len(total & source.labels)
    main = bool(target.alias) and target.main in source.text
    full = bool(target.key) and target.full in source.text
    condensed = len(target.alias) > 3 and target.alias in source.dense
    ratio_ = count / max(1, len(total))
    strength = 5.0 * full + 3.0 * main + 2.0 * condensed + ratio_
    return (
        strength,
        full,
        main,
        condensed,
        ratio_,
        ratio(signal, source.labels),
        target.last in source.labels,
        target.head in source.labels,
        target.main in source.first,
        count,
        source.text.count(target.main) if main else 0,
    )


def title_query(t, q, query, raw):
    words = t.words
    return (
        bool(t.key) and t.raw in raw,
        bool(t.key) and t.full in query.text,
        bool(t.alias) and t.main in query.text,
        len(t.key) >= 3 and t.key in query.dense,
        len(t.alias) >= 3 and t.alias in query.dense,
        ratio(words, query.labels),
        ratio(t.chosen, query.rich),
        ratio(query.rich, t.chosen),
        len(t.chosen & query.rich),
        len(words & query.labels),
        t.last in query.labels,
        t.head in query.labels,
        len(t.alias),
        len(t.key),
        t.counts,
        len(t.chosen),
        len(q),
        len(query.rich),
        t.main != t.full,
    )


def graph(titles, docs):
    n = len(titles)
    linkmap = np.zeros((n, n, 11), "f")
    for j, item in enumerate(titles):
        for i, source in enumerate(docs):
            if i != j:
                linkmap[i, j] = link(source, item)
    return linkmap


def collapse(req):
    """Coalesce exact title duplicates. Numbered positions are the articles' original indices."""
    by_name = {}
    for t, s in zip(req.titles, req.sentences, strict=True):
        if t not in by_name or len(s) > len(by_name[t]):
            by_name[t] = s
    return tuple(by_name.keys()), tuple(by_name.values())


def active_cues(q):
    return tuple(int(k in q) for k in CUES)


def ranked(a):
    x = np.asarray(a)
    return (x[:, None] < x[None, :]).sum(1)


class Network:
    def __init__(self, row):
        self.row = row
        self.names, self.sentences = collapse(row)
        self.n = n = len(self.names)
        if not 2 <= n <= 10:
            raise ValueError("Check number of supplied articles")
        self.labels = names = tuple(title(x) for x in self.names)
        self.body = body = tuple(article(s) for s in self.sentences)
        self.query = q = article((row.question,))
        self.query_words = qq = terms(row.question)
        self.cues = active_cues(q.text)
        self.anchor = x = np.asarray(
            [title_query(t, qq, q, row.question.lower()) for t in names], "f"
        )
        likely = (
            12 * x[:, 0]
            + 9 * x[:, 1]
            + 4 * x[:, 2]
            + 2 * x[:, 3]
            + x[:, 4]
            + x[:, 5]
            + 0.05 * x[:, 12]
        )
        mark = x[:, :5].max(1) > 0
        # A part of a name should not count as a second independent anchor.
        for j, t in enumerate(names):
            if mark[j]:
                if any(
                    mark[i] and len(o.full) > len(t.full) and t.full in o.full and x[i, 1]
                    for i, o in enumerate(names)
                    if i != j
                ):
                    mark[j] = False
                    likely[j] -= 8
        self.explicit = mark
        self.anchor_score = likely
        self.links = links = graph(names, body)
        self.roots = roots = mark.astype("f")
        if not mark.any():
            roots[likely.argmax()] = 1
        self.adjacency = links[:, :, 0]
        self.incoming = roots @ self.adjacency

    def features(self):
        n = self.n
        reach = self.adjacency
        anchor = self.anchor_score
        ref = self.roots
        incoming = self.incoming
        source = np.arange(n)
        root_out = reach * ref[:, None]
        q = self.query
        sig = []
        for i, t in enumerate(self.body):
            sig.append(
                [
                    len(t.sentences),
                    len(t.labels),
                    len(t.text),
                    len(t.labels & q.labels),
                    len(t.rich & q.rich),
                    ratio(q.rich, t.rich),
                    ratio(q.labels, t.labels),
                    self.labels[i].main in t.first,
                    len(t.first),
                    sum(v.main in t.first for j, v in enumerate(self.labels) if i != j),
                    sum(w in q.rich for w in self.labels[i].chosen),
                ]
            )
        features = [
            self.anchor,
            np.asarray(sig),
            self.explicit,
            ref,
            anchor,
            ranked(anchor),
            anchor.max() - anchor,
            incoming,
            incoming - incoming.max(),
            ranked(incoming),
            ranked((1 - ref) * incoming),
            reach.sum(0),
            reach.max(0),
            reach.sum(1),
            reach.max(1),
            root_out.max(0),
            (root_out > 1).sum(0),
            (root_out > 7).sum(0),
            (reach > 1).sum(0),
            (reach > 7).sum(0),
            reach @ ref,
            self.links.max(0),
            self.links.max(1),
            (self.links * ref[:, None, None]).max(0),
            (self.links * ref[None, :, None]).max(1),
            ((reach == reach.max(1, keepdims=True)) * ref[:, None]).sum(0),
            (root_out / (root_out.sum(1, keepdims=True) + 1e-8)).sum(0),
            anchor @ reach,
            reach @ anchor,
            (incoming @ reach),
            self.links[np.argmax(root_out, axis=0), source],
            np.broadcast_to(
                [ref.sum(), self.explicit.sum(), incoming.max(), n, *self.cues],
                (n, len(self.cues) + 4),
            ),
        ]
        return np.column_stack(features).astype("f")

    def count_features(self):
        x = self.anchor_score
        return np.asarray(
            [
                len(self.query_words),
                len(self.query.rich),
                self.explicit.sum(),
                np.sum(self.incoming > 2),
                np.sum(self.incoming > 7),
                *np.sort(x)[-2:],
                *np.sort(self.incoming)[-2:],
                *self.cues,
            ],
            "f",
        )

    def basic(self, k):
        score = self.incoming + 12 * self.roots + self.anchor_score * 0.1
        return np.argsort(-score, kind="stable")[:k]

    def nameset(self, positions):
        return {self.names[i] for i in positions}
