"""Minimal separation of supplied mentions from held-out relationship labels."""

import hashlib
import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

DIR = Path(__file__).resolve().parents[1] / "tmp" / "atlas-doc"
CKPT = "93bda3f3f2de91290f399c823900c4d2166cdbacb004d661a2cec9b7c03d7ece"
SPLITS = ("dev", "train", "test")
VERSIONS = ("original", "expanded")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def items(split, version="original"):
    if split not in SPLITS or version not in VERSIONS:
        raise ValueError("Check release and split")
    name = f"{split}_revised" if version == "original" else f"re2docred_{split}_re"
    with (DIR / f"{name}.json").open() as f:
        return json.load(f)


@cache
def codes():
    ids = json.loads((DIR / "atlop-config.json").read_text())["rel2id"]
    order = tuple(sorted(ids, key=ids.get))
    assert tuple(ids[k] for k in order) == tuple(range(1, 97))
    return order


@cache
def meanings():
    info = json.loads((DIR / "atlop-rel_info.json").read_text())
    return {k: info[k]["label"] for k in codes()}


@dataclass(frozen=True)
class Mention:
    sentence: int
    start: int
    stop: int
    kind: str
    name: str


@dataclass(frozen=True)
class Article:
    title: str
    lines: tuple
    entities: tuple

    @classmethod
    def from_record(cls, q):
        return cls(
            q["title"],
            tuple(tuple(s) for s in q["sents"]),
            tuple(
                tuple(Mention(m["sent_id"], *m["pos"], m["type"], m["name"]) for m in group)
                for group in q["vertexSet"]
            ),
        )

    def literal(self, m):
        if not (
            0 <= m.sentence < len(self.lines)
            and 0 <= m.start < m.stop <= len(self.lines[m.sentence])
        ):
            raise IndexError("Missing address")
        return " ".join(self.lines[m.sentence][m.start : m.stop])


def inputs(split):
    return [Article.from_record(q) for q in items(split)]


def gold(q):
    return {(r["h"], r["r"], r["t"]) for r in q["labels"]}


def training_facts(version="original"):
    facts = set()
    for q in items("train", version):
        groups = q["vertexSet"]
        for h, role, t in gold(q):
            facts.update((a["name"], role, b["name"]) for a in groups[h] for b in groups[t])
    return facts


def seen(article, h, role, t, facts):
    return any(
        (a.name, role, b.name) in facts for a in article.entities[h] for b in article.entities[t]
    )


@cache
def pairs(n):
    if not 0 <= n < 1000:
        raise ValueError("Invalid entity count")
    return np.where(~np.eye(n, dtype=bool))


def row(h, t, n):
    if h == t or min(h, t) < 0 or max(h, t) >= n:
        raise ValueError("Check directed endpoints")
    return h * (n - 1) + t - int(t > h)


def flatten(doc, facts):
    """Integer key for each triple within this document in the model's output order."""
    n = len(doc.entities)
    index = {x: i for i, x in enumerate(codes())}
    return sorted({row(h, t, n) * 96 + index[r] for h, r, t in facts})


def triples(n, values, shift=0.0):
    if values.shape != (n * (n - 1), 96):
        raise ValueError("Incorrect score count")
    h, t = pairs(n)
    keys = codes()
    ij, k = np.nonzero(values > shift)
    return {(int(h[j]), keys[i], int(t[j])) for j, i in zip(ij, k, strict=True)}
