"""Define a workload without using answerability, answer keys or earlier predictions."""

from dataclasses import dataclass
from hashlib import sha256

import orjson


@dataclass(frozen=True)
class Fixed:
    title: str
    sentence: str
    property: str

    def key(self):
        return self.title, self.sentence, self.property


def request(row, known=False):
    if known:
        return Fixed(row.title, row.text, row.relation)
    return row.request()


def identifier(q):
    v = q.key() if isinstance(q, Fixed) else (q.title, q.sentence, q.question)
    return sha256(orjson.dumps(v)).digest()


def distinct(panel, count=10000, known=False):
    indices = {}
    for i, example in enumerate(panel):
        indices.setdefault(request(example, known), i)
    if not 0 < count <= len(indices):
        raise ValueError(f"{count} requested from {len(indices)} distinct inputs")
    values = sorted(indices, key=identifier)[:count]
    return [indices[q] for q in values], values


def fingerprint(rows):
    return sha256(b"".join(map(identifier, rows))).hexdigest()
