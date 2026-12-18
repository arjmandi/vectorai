"""Enumerate legal displays and possible labels using no target strings."""

import sys
from dataclasses import dataclass
from time import perf_counter as clock

import numpy as np

from src.acacia import Inventory, documents, inventory
from src.azalea_display import decode
from src.azalea_scope import Guard
from src.guten import WIDTHS, Shelf, check
from src.mimosa_views import POLICIES
from src.sumac_data import table
from src.sycamore_display import NAMES, UNSEEN
from src.tamarind import fingerprint
from src.tulip import digest
from src.velocity_store import check_seals

from .common import write
from .guten_data import catalog, inputs
from .mimosa_views import open_views

COLUMNS = ("words", "sentences", "guarded", "partial", "broken", "markers")
SIZE = {"val": 16, "test": 60}


@dataclass(frozen=True)
class Offer:
    views: tuple
    votes: np.ndarray
    shape: np.ndarray
    outcome: Inventory
    source: tuple

    def audit(self):
        check(self.votes.shape == (1200, 3) and self.votes.dtype.kind == "i")
        check(1 <= len(self.views) == self.outcome.n <= 3600)
        check(tuple(sorted(set(self.views))) == self.views)
        check(np.array_equal(np.unique(self.votes), np.arange(len(self.views))))
        check((self.shape[self.votes, 0] <= WIDTHS).all() and not self.shape[:, 4].any())
        check(not self.outcome.bits[0].any())
        check(self.outcome.found(np.zeros(len(self.views), bool)))
        flat = list(dict.fromkeys(t for d in self.source for t in d))
        check(len(flat) == self.outcome.pieces)
        for i in np.linspace(0, len(flat), min(8, len(flat)), endpoint=False, dtype=int):
            text = flat[i]
            a = int(i) % (len(text))
            b = min(len(text), a + 1 + int(i) % 37)
            key = text[a:b]
            if not key.strip():
                key = text
            actual = [any(key in s for s in d) for d in self.source]
            check(any(actual) and self.outcome.found(actual))

    def fingerprint(self):
        pieces = np.asarray([len(v) for v in self.views], "i")
        spans = np.asarray([r for v in self.views for r in v], "i").reshape(-1, 2)
        return fingerprint(pieces, spans, self.votes, self.shape, self.outcome.bits)


def offer(shelf, guard, slots):
    union = tuple(sorted({p for path in slots for p in path}))
    order = {p: k for k, p in enumerate(union)}
    indices = np.array([[order[p] for p in path] for path in slots], "i")
    shape = np.array([[r[k] for k in COLUMNS] for r in (guard.inspect(u) for u in union)], "i")
    docs = documents(shelf, union)
    result = Offer(union, indices, shape, inventory(docs), docs)
    return result


def read(meta, mimosa, sycamore):
    from .sycamore_predict import name

    b = meta["book"]
    check(b == mimosa["book"] == sycamore["book"] and meta["input"] == sycamore["input"])
    a = open_views(mimosa)
    f = name(meta["split"], "views", b)
    check(digest(f) == sycamore["views_sha"])
    with np.load(f) as z:
        d = dict(z)
    check(tuple(a["names"]) == POLICIES and tuple(d["names"])[: len(NAMES)] == NAMES)
    check(tuple(d["names"])[len(NAMES) :] == ((UNSEEN,) if meta["split"] == "test" else ()))
    queries = [[] for _ in range(30)]
    for v in (a, d):
        for i, _, k, path in decode(v, list(v["names"])):
            if k != UNSEEN:
                queries[i].append(tuple(path))
    check(all(len(x) == 1200 for x in queries))
    return queries


def books(part):
    check(part in SIZE)
    check_seals(
        "ACACIA-PLAN",
        "ACACIA-INPUTS-PLAN",
        "ACACIA-CORE",
        "ACACIA-INPUT-CODE",
        "MIMOSA-" + part.upper() + "-VIEWS",
        "SYCAMORE-" + part.upper() + "-VIEWS",
        "GUTEN-DATA",
    )
    metadata = catalog(part)
    check(len(metadata) == SIZE[part])
    for meta, x, y in zip(
        metadata,
        table("mimosa_" + part + "_views"),
        table("sycamore_" + part + "_views"),
        strict=True,
    ):
        book = inputs(meta)
        shelf = Shelf.build(book.chunks)
        yield meta, book, shelf, Guard.from_shelf(shelf), read(meta, x, y)


def stem(part):
    return "acacia_" + part + "_inputs"


def audit_panel(part, act):
    check(act in ("export", "verify"))
    if act == "verify":
        check_seals("ACACIA-" + part.upper() + "-INPUTS")
    rows = []
    start = clock()
    for meta, book, shelf, guard, queries in books(part):
        check(len(book.questions) == len(queries))
        prior = clock()
        for i, slots in enumerate(queries):
            t = clock()
            r = offer(shelf, guard, slots)
            elapsed = clock() - t
            r.audit()
            sizes = [len(np.unique(x)) for x in r.votes.T]
            a = r.outcome
            rows.append(
                dict(
                    part=part,
                    book=meta["book"],
                    question=i,
                    short=sizes[0],
                    middle=sizes[1],
                    long=sizes[2],
                    views=len(r.views),
                    empty=int((r.shape[:, 0] == 0).sum()),
                    runs=sum(map(len, r.views)),
                    pieces=a.pieces,
                    letters=a.letters,
                    states=a.states,
                    valid=a.valid,
                    patterns=len(a.bits),
                    mask_bytes=a.bits.nbytes,
                    capacity_bytes=a.states * a.bits.shape[1] * 8,
                    sha=r.fingerprint(),
                    seconds=elapsed,
                )
            )
        print(
            part,
            act,
            meta["book"],
            len(rows),
            round(clock() - prior, 3),
            round(clock() - start, 3),
            flush=True,
        )
    label = stem(part)
    if act == "export":
        write(label, rows)
    for r, s in zip(rows, table(label), strict=True):
        check(float(s["seconds"]) > 0)
        check(
            {k: str(v) for k, v in r.items() if k != "seconds"}
            == {k: v for k, v in s.items() if k != "seconds"}
        )
    print(label, act, len(rows))


if __name__ == "__main__":
    audit_panel(*sys.argv[1:])
