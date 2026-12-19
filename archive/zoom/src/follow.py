"""Versioned answers for a source account. Each span must survive at the stated address."""

from collections import defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256

import orjson

from .fact_answer import Plan, date
from .fact_live import nominate
from .fact_read import Request
from .fact_time import expand, older
from .two_titles import collapse

EMPTY = ("", (), (), (), "unknown")


def version(q):
    """The entire visible set and the current sentence boundaries are part of the key."""
    return sha256(orjson.dumps((q.titles, q.sentences))).digest()


def views(q):
    return dict(zip(*collapse(q), strict=True))


def locations(previous, table):
    _, spans, support, labels, _ = previous
    if len(spans) != len(labels):
        raise ValueError("A claim needs an address")
    coordinates = {tuple(x) for x in support}
    index = defaultdict(list)
    for (name, j, a, b, v), (key, role, x) in zip(spans, labels, strict=True):
        if not (
            key == name
            and x == v
            and (name, j) in coordinates
            and name in table
            and 0 <= j < len(table[name])
            and 0 <= a < b <= len(table[name][j])
            and table[name][j][a:b] == v
        ):
            raise ValueError("Lost a quoted claim")
        index[(name, role)].append((j, a, b, v))
    return index


@dataclass(frozen=True)
class Saved:
    source: bytes
    question: str
    reply: tuple

    @classmethod
    def from_answer(cls, q, reply):
        locations(reply, views(q))
        return cls(version(q), q.question, tuple(reply))

    def encode(self):
        return self.source + orjson.dumps((self.question, self.reply))

    @classmethod
    def decode(cls, data):
        if len(data) < 33:
            raise ValueError("Missing version")
        question, reply = orjson.loads(data[32:])
        return cls(data[:32], question, tuple(reply))


def leaf(name, role, slot):
    if not slot:
        return EMPTY
    j, a, b, x = slot
    return (x, ((name, j, a, b, x),), ((name, j),), ((name, role, x),), "leaf")


def align(frame, q, book):
    """The type and relation of each operand must agree. No reuse across different roles."""
    labels = {u for u, _ in book}
    if not set(frame.named) <= labels or len(labels) != frame.count:
        return (), ()
    parts = tuple(expand(frame, Request.from_question(nominate(q, labels), frame)))
    if {(a.name, a.role) for a in parts} != set(book):
        return (), ()
    return parts, tuple(tuple(book[a.name, a.role]) for a in parts)


def compare(query, q, reply, dictionary, registry):
    """Re-evaluate an explicit comparison. Only the bound operands survive an operator edit."""
    book = locations(reply, views(q))
    parts, selected = align(query.frame, q, book)
    if not parts or not all(selected):
        return None
    op = query.operation
    head = [x[0] for x in selected]
    frame = query.frame
    if op in ("shorter", "longer"):
        out = older(parts, head, reverse=op == "shorter")
        if not out:
            return None
    else:
        plan = Plan.resolve(frame, parts, head, registry)
        if len(plan.left) != 2 or len(plan.right) != 2:
            return None
        a, b = plan.right
        if op in ("same", "different", "more", "fewer"):

            def values(i):
                return {dictionary.key(parts[i].role, value[3]) for value in selected[i]}

            x, y = values(a), values(b)
            if op in ("same", "different"):
                overlap = bool(x & y)
                out = "yes" if overlap == (op == "same") else "no"
            else:
                first = len(x) >= len(y) if op == "more" else len(x) <= len(y)
                out = parts[plan.left[0 if first else 1]].name
        elif op in ("earlier", "later"):
            x, y = (date(head[i][3]) for i in plan.right)
            if not (x[0] and y[0]):
                return None
            first = x <= y if op == "earlier" else x >= y
            out = parts[plan.left[0 if first else 1]].name
        else:
            return None
    return (out, *reply[1:4], op)


def recall(q, query, stored, dictionary, registry, leaf_only=False):
    if stored.source != version(q):
        return None
    if query.leaf:
        r = query.frame
        name, role = r.named[0], r.left
        choices = locations(stored.reply, views(q)).get((name, role), ())
        return leaf(name, role, choices[0]) if len(choices) == 1 else None
    if not leaf_only and query.compare:
        return compare(query, q, stored.reply, dictionary, registry)
    return None


def auxiliary_frame(query):
    """An existing two-edge graph needs a downstream role even to score its first link.

    Occupation is a fixed nuisance covariate for this diagnostic. The proposed
    downstream property is never used as a claim or supplied as the answer.
    """
    if not query.leaf:
        raise ValueError("Only a one-edge read needs a linked-title control")
    return replace(query.frame, count=2, right="occupation")
