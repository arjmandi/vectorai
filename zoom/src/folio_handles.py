"""Permit the writer, caller and grader to see only their own inputs."""

import csv
from dataclasses import dataclass

from .folio_data import ROOT, SPLITS, digest, fetch, pack


@dataclass(frozen=True)
class Book:
    prefix: list[int]
    repeat: list[int]

    def __post_init__(self):
        if not self.prefix or not self.repeat or min(*self.prefix, *self.repeat) < 0:
            raise ValueError("Missing or invalid inputs")


@dataclass(frozen=True)
class Ref:
    split: str
    article: int
    doc: str
    queries: str
    index: str

    def name(self, kind):
        return f"{self.article:03d}.{kind}"

    def open(self):
        return Book(**fetch(self.split, self.name("doc"), self.doc))

    def requests(self):
        return fetch(self.split, self.name("queries"), self.queries)

    def labels(self):
        return fetch(self.split, self.name("index"), self.index)


def references(split):
    raw = (ROOT / "results/folio_inputs.csv").read_bytes()
    receipt = (ROOT / "FOLIO-INPUTS.sha256").read_text().split()
    if [digest(raw), "results/folio_inputs.csv"] != receipt:
        raise ValueError("Wrong input inventory")
    items = [x for x in csv.DictReader(raw.decode().splitlines()) if x["split"] == split]
    if (len(items), sum(int(r["n"]) for r in items)) != SPLITS[split]:
        raise ValueError("Incomplete panel")
    return [Ref(split, i, r["doc"], r["queries"], r["index"]) for i, r in enumerate(items)]


def trial(pair, limit=384):
    """Truncate the *first training* document at the token level to test interfaces cheaply."""
    if pair.split != "train" or pair.article != 0 or limit < 64:
        raise ValueError("Trial restricted to the first training example")
    original = pair.open()
    if limit > min(len(original.prefix), len(original.repeat)):
        raise ValueError("Choose a shorter slice")
    return Book(original.prefix[:limit], original.repeat[:limit])


def commit(frame):
    return digest(pack(frame))
