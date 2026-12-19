"""Exact interval reconstruction and measured random access. Requires no answer keys."""

import hashlib
import itertools
import sys
import zlib
from dataclasses import dataclass
from time import perf_counter as clock

import numpy as np

from src.data import OUT, RESULTS
from src.guten import Shelf, check, ranges
from src.guten_clauses import Library, describe
from src.guten_terms import Dictionary
from src.native import extension
from src.punct import Packed, Stream
from src.velocity_store import check_seals

from .common import write
from .guten_data import catalog, inputs
from .reader_replay import records
from .sparse_capture import load as replies
from .sparse_live import FINAL, PRIMARY
from .veto_views import arrays, save

FILE = OUT / "punct-codes.npz"
ORDER = ("eager", "stream", "packed")
BUILD = dict(zip(ORDER, (Library, Stream, Packed), strict=True))
SHUFFLE = tuple(itertools.permutations(ORDER))
REPEATS = 3


@dataclass(frozen=True)
class Pages:
    ptr: np.ndarray
    left: np.ndarray
    right: np.ndarray
    parent: np.ndarray

    @property
    def n(self):
        return int(self.ptr[-1])

    @classmethod
    def make(cls, sizes):
        check(
            sizes.ndim == 1
            and sizes.dtype.kind == "i"
            and (sizes > 0).all()
            and int(sizes.sum()) < 2**30
        )
        ptr = np.cumsum(np.r_[0, sizes], dtype="i4")
        a = [
            (ptr[j] + u, ptr[j] + v, j)
            for j, n in enumerate(sizes)
            for u, v, _, _ in ranges(int(n))
        ]
        return cls(ptr, *np.asarray(a, "i4").T)


def retrieve(t, ids):
    group, interval, count = t.sample(ids)
    a, b = interval.T
    low = t.levels[a]
    high = t.levels[b]
    hard = t.hard[b - 1] - t.hard[a]
    soft = t.soft[b - 1] - t.soft[a]
    return group, interval, count, low, high, hard, soft


def sign(arrays):
    h = hashlib.sha256()
    for x in arrays:
        z = np.ascontiguousarray(x, dtype=x.dtype.newbyteorder("<"))
        h.update(z.dtype.str.encode())
        h.update(str(z.shape).encode())
        h.update(z)
    return h.hexdigest()


def same(before, after):
    check(
        len(before) == len(after)
        and all(np.array_equal(a, b) for a, b in zip(before, after, strict=True))
    )


def scan(shelf, t):
    idx = np.arange(shelf.n + 1, dtype="i4")
    prefix = (t.levels[idx], t.hard[idx], t.soft[idx])
    vals = retrieve(t, np.arange(len(shelf.left), dtype="i4"))
    return prefix + vals


def demands(calls, k, book, method):
    s = calls["methods"].tolist().index(method)
    b = calls["book"].tolist().index(int(book))
    work = calls["history"][b, s] > 0
    waves = calls["expanded"][b, s]
    targets = calls["ids"][b, s]
    check((targets >= 0).all() and (targets < k).all())
    for turn in range(1, int(waves.max()) + 1):
        for kind, mask in (("reply", work), ("syntax", ~work)):
            i, j = np.nonzero(mask & (waves == turn))
            if len(i):
                yield kind, i, j, targets[i, j]


def timed(t, items):
    count = 0
    start = clock()
    for _, _, _, ids in items:
        count += len(retrieve(t, ids)[1])
    return clock() - start, count


def travel(book, inventory, calls, order, group):
    items = list(demands(calls, group, book, PRIMARY))
    for _, _, _, ix in items:
        target = retrieve(inventory["eager"], ix)
        for k in ("stream", "packed"):
            same(target, retrieve(inventory[k], ix))
    log = []
    total = set()
    for r in range(REPEATS):
        for slot, k in enumerate(order[r:] + order[:r]):
            sec, n = timed(inventory[k], items)
            total.add(n)
            log.append(dict(book=book, rep=r, slot=slot, method=k, seconds=sec))
    check(len(total) == 1)
    return dict(calls=len(items), requests=sum(len(v[1]) for v in items), spans=total.pop()), log


def features(m, shelf, q, inventory, calls, source):
    d = Dictionary.build(shelf)
    _, tables = replies(m, source)
    data = tables["product"]
    size = 0
    spans = 0
    entries = 0
    for kind, i, j, ix in demands(calls, len(shelf.left), m["book"], "product.initial_1_8_12"):
        check(np.array_equal(ix, data["ids"][i, j]))
        ref = None
        for lib in inventory.values():
            z = describe(lib, d, q, data, i, j, kind)
            if ref is None:
                ref = z
            else:
                check(z.names == ref.names)
                same((ref.x, ref.groups, ref.spans, ref.sizes), (z.x, z.groups, z.spans, z.sizes))
        size += len(i)
        spans += len(ref.spans)
        entries += ref.x.size
    return dict(features=size, terms=spans, entries=entries)


def encode(m, position, calls, source):
    book = inputs(m)
    shelf = Shelf.build(book.chunks)
    order = SHUFFLE[position % len(SHUFFLE)]
    inventory = {}
    fees = {}
    for k in order:
        t = clock()
        inventory[k] = BUILD[k].build(shelf)
        fees[k + "_seconds"] = clock() - t
        fees[k + "_bytes"] = inventory[k].bytes
    for k in ORDER:
        item = inventory[k]
        values = (
            (item.bits,)
            if k == "packed"
            else tuple(a for a in vars(item).values() if isinstance(a, np.ndarray))
        )
        fees[k + "_zlib"] = len(zlib.compress(b"".join(v.tobytes() for v in values), 6))
    original = scan(shelf, inventory["eager"])
    for k in ("stream", "packed"):
        same(original, scan(shelf, inventory[k]))
    v = dict(
        book=m["book"],
        split=m["split"],
        input=m["input"],
        words=shelf.n,
        passages=len(shelf.chunks),
        regions=len(shelf.left),
        phrases=len(original[4]),
        breaks=int((original[0] > 0).sum()),
        first=order[0],
        digest=sign(original),
        **fees,
    )
    more = []
    if m["split"] == "test":
        costs, more = travel(m["book"], inventory, calls, order, len(shelf.left))
        v.update(**costs, **features(m, shelf, book.questions, inventory, calls, source))
    else:
        v.update(calls=0, requests=0, spans=0, features=0, terms=0, entries=0)
    return v, more, (np.diff(shelf.ptr), inventory["packed"].bits)


def prepare(pilot):
    check_seals(
        "PUNCT-PLAN",
        "PUNCT-CODE",
        "GUTEN-DATA",
        "GUTEN-CLAUSES",
        "SPARSE-LIVE-DELIVERIES",
        "SPARSE-LIVE-GRADES",
        "SPARSE-CAPTURE-CODE",
        "SPARSE-OBSERVATIONS",
        "SPARSE-CHOICE",
    )
    extension("punct")
    calls = arrays(FINAL)
    source = {r["book"]: r for r in records("sparse_capture")}
    check(len(source) == 100)
    first = catalog("train")[0]
    warm, _, _ = encode(first, 0, calls, source[first["book"]])
    print("warm", warm, flush=True)
    if pilot:
        m = catalog("test")[0]
        v, moves, _ = encode(m, 1, calls, source[m["book"]])
        print("pilot", v, moves[:3], flush=True)
        return
    check(
        not FILE.exists()
        and not (RESULTS / "punct_books.csv").exists()
        and not (RESULTS / "punct_visits.csv").exists()
    )
    logs, visits, books, planes = [], [], [], []
    for i, m in enumerate(catalog()):
        v, prices, (sizes, raw) = encode(m, i, calls, source[m["book"]])
        books.append(sizes)
        planes.append(raw)
        logs.append(v)
        visits += prices
        print(i + 1, m["book"], v["phrases"], v["packed_bytes"], v["entries"], flush=True)
    save(
        False,
        FILE,
        dict(
            book=np.array([v["book"] for v in logs], "i4"),
            boundaries=np.cumsum([0, *map(len, books)], dtype="i4"),
            length=np.concatenate(books),
            offset=np.cumsum([0, *map(len, planes)], dtype="i4"),
            bits=np.concatenate(planes),
        ),
    )
    write("punct_books", logs)
    write("punct_visits", visits)
    print(FILE.stat().st_size, sum(v["phrases"] for v in logs), sum(v["entries"] for v in logs))


if __name__ == "__main__":
    check(sys.argv[1:] in (["pilot"], ["run"]))
    prepare(sys.argv[1] == "pilot")
