"""Read a phrase, its parent sentence, and its suggested link to another article."""

from dataclasses import dataclass

import numpy as np

from .fact_codec import RELATIONS
from .fact_labels import bare, title_score
from .fact_spans import END, LOG, PEAK, START, decision, fields
from .two_roles import source_key
from .two_titles import normalized


@dataclass(frozen=True)
class Request:
    name: str
    lines: tuple
    role: str
    h: str
    named: bool
    related: tuple
    count: int
    frequency: int
    ambiguity: int

    @classmethod
    def from_question(cls, p, f):
        roles = f.channels(p.row.question, p.titles)
        result = []
        for t, doc, role in zip(p.titles, p.lines, roles, strict=True):
            named = t in f.named
            related = ()
            if f.right and named:
                related = tuple(
                    (u, lines)
                    for u, lines in zip(p.titles, p.lines, strict=True)
                    if u not in f.named
                )
            result.append(
                cls(
                    t,
                    doc,
                    role,
                    source_key(t, doc),
                    named,
                    related,
                    len(p.ids),
                    f.hits,
                    f.collisions,
                )
            )
        return result

    def facts(self, history):
        return history.find(self.name, self.lines, self.role)

    def structure(self, history):
        """Compatible observations in earlier training sources and title cues. No writer."""
        record = self.facts(history)
        linked = tuple((bare(t), history.tags(t)) for t, s in self.related)
        all_text = [normalized(s) for s in self.lines]
        reference = history.answers.get(self.name, {}).get("".join("".join(self.lines).split()), {})
        fixed = [
            RELATIONS.index(self.role),
            int(self.named),
            len(self.related),
            self.count,
            self.frequency,
            self.ambiguity,
            len(reference),
            len(record),
            len({j for j, _, _ in record}),
            len(self.lines),
        ]
        rows = []
        for i, s in enumerate(all_text):
            on = [(a, b) for j, a, b in record if i == j]
            known = sum(n for t, aliases in linked for text, n in aliases if normalized(text) in s)
            rows.append(
                [
                    *fixed,
                    int(bool(on)),
                    len(on),
                    sum(t in s for t, al in linked),
                    known,
                    i,
                    len(self.lines) - i,
                    int(len(self.lines[i]) > 0),
                ]
            )
        return np.asarray(rows, "f")


@dataclass(frozen=True)
class Location:
    article: Request
    source: object
    scores: np.ndarray

    @classmethod
    def fetch(cls, table, a, width=30, temperature=1.0):
        c, v = table.read(a.h, a.role, len(a.lines), width, temperature)
        return cls(a, c, v)

    def phrase(self, row):
        if not 0 <= row < len(self.scores):
            raise IndexError("Check sentence")
        a, b = int(self.scores[row, START]), int(self.scores[row, END])
        if a < 0:
            return None
        return self.source.extract(self.article.lines, a, b)

    def top(self, key="joint"):
        best = decision(self.scores, key)
        return None if best is None else self.phrase(best[0])

    def design(self, vocabulary):
        a = self.article
        terms = vocabulary.get(a.role, {})
        rows = []
        for j, s in enumerate(a.lines):
            slot = self.phrase(j)
            if slot is None:
                rows.append([0.0] * 19)
                continue
            _, p, q, text = slot
            if s[p:q] != text:
                raise ValueError("Check source span")
            token = text.lower().strip()
            links = max((title_score(t, text) for t, z in a.related), default=0.0)
            present = sum(bool(token) and token in " ".join(z[:2]).lower() for t, z in a.related)
            rows.append(
                [
                    1,
                    p,
                    len(s) - q,
                    p / len(s),
                    q / len(s),
                    q - p,
                    len(token.split()),
                    int(text[0].isupper()),
                    int(text[0].isdigit()),
                    int(text[-1].isdigit()),
                    int(text[-1].isalpha()),
                    int(p > 0 and s[p - 1].isalnum()),
                    int(q < len(s) and s[q].isalnum()),
                    int(token in terms),
                    terms.get(token, 0),
                    links,
                    present,
                    title_score(a.name, text),
                    int(text in a.name),
                ]
            )
        features = fields(self.scores)
        indexed = np.asarray(rows, "f")
        nearby = []
        for k in (LOG, PEAK):
            values = np.maximum(-80.0, self.scores[:, k])
            nearby.extend((np.r_[-80, values[:-1]], np.r_[values[1:], -80]))
        return np.column_stack((features, indexed, *nearby)).astype("f")


def anchored(p, record):
    """Fixed tie order within an article, favoring a compatible observed phrase."""
    for j in p:
        for i, a, b in record:
            if i == j:
                return i, a, b
    return None
