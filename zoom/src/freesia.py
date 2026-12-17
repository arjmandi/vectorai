"""Independent, bounded responses to previously committed evidence. No references."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .azalea_display import decode
from .guten import WIDTHS, check

MAX_NEW = 48
ROLE = "Answer the question briefly using the following excerpts from a book."
GAP = "\n[...]\n"


def parts(shelf, path, width):
    bits = []
    length = 0
    prev = -1
    for a, b in path:
        check(0 <= a < b <= shelf.n and a > prev)
        for j, u, v, text in shelf.window(a, b):
            check(
                text == shelf.chunks[j][shelf.begin[u] : shelf.end[v - 1]]
                and len(text.split()) == v - u
            )
            bits.append(text)
            length += v - u
        prev = b
    check(length <= width and length == sum(b - a for a, b in path))
    return tuple(bits)


def message(q, bits):
    check(q.strip() and all(x.strip() for x in bits))
    return ROLE + "\n" + GAP.join(bits) + "\nQuestion. " + q + "\nAnswer."


def displays(groups, primary, n=30):
    names = []
    routes = []
    for family, record in groups:
        keys = tuple(record["names"].tolist())
        check(len(set(keys)) == len(keys))
        names.extend(family + "." + k for k in keys)
        base = np.empty((n, len(keys), 3), object)
        for i, j, _, v in decode(record, keys):
            for t, run in enumerate(v):
                base[i, j, t] = run
        routes.append(base)
    i = names.index(primary)
    runs = np.concatenate(routes, axis=1)
    control = np.empty((n, 2, 3), object)
    control[:, 0:1] = np.roll(runs[:, i : i + 1], -1, axis=0)
    control[:, 1].fill(())
    names += ["displaced", "blank"]
    check(len(set(names)) == len(names))
    return tuple(names), np.concatenate((runs, control), axis=1)


@dataclass(frozen=True)
class Requests:
    names: tuple
    lookup: np.ndarray
    question: np.ndarray
    ids: tuple
    size: np.ndarray
    pieces: np.ndarray

    def key(self):
        h = sha256("\n".join(self.names).encode())
        for x in (self.lookup, self.question, self.size, self.pieces):
            h.update(np.asarray(x, dtype="<i4").tobytes())
        for seq in self.ids:
            h.update(np.asarray([len(seq), *seq], dtype="<i4").tobytes())
        return h.hexdigest()


def prepare(shelf, questions, groups, primary, t):
    names, runs = displays(groups, primary)
    check(len(questions) == len(runs) == 30)
    address = np.zeros(runs.shape, "i")
    ids = []
    pos = []
    size = np.zeros_like(address)
    pieces = np.zeros_like(address)
    for i, question in enumerate(questions):
        look = {}
        byid = {}
        for j, paths in enumerate(runs[i]):
            for h, path in enumerate(paths):
                width = WIDTHS[h]
                if path not in look:
                    bits = parts(shelf, path, width)
                    raw = message(question, bits)
                    enc = tuple(t.encode(raw, add_special_tokens=False).ids)
                    check(len(enc) > 0 and min(enc) >= 2)
                    if enc not in byid:
                        byid[enc] = len(ids)
                        ids.append((*enc, 1))
                        pos.append(i)
                    look[path] = (byid[enc], sum(len(z.split()) for z in bits), len(bits))
                address[i, j, h], size[i, j, h], pieces[i, j, h] = look[path]
                check(size[i, j, h] <= width)
    check(np.array_equal(np.unique(address), np.arange(len(ids))))
    check(
        (np.array(pos)[address] == np.arange(30)[:, None, None]).all() and (size[:, -1] == 0).all()
    )
    p = names.index(primary)
    check(np.array_equal(size[:, -2], np.roll(size[:, p], -1, axis=0)))
    return Requests(names, address, np.array(pos, "i"), tuple(ids), size, pieces)


def cut(row):
    check(len(row) > 1 and row[0] == 0 and len(row) <= MAX_NEW + 1)
    y = list(row[1:])
    if 1 in y:
        i = y.index(1)
        check(all(j == 0 for j in y[i + 1 :]))
        return tuple(y[: i + 1])
    check(len(y) == MAX_NEW)
    return tuple(y)


def batches(ids, limit, slots=5000):
    order = sorted(range(len(ids)), key=lambda i: (len(ids[i]), i))
    check(limit >= 1 and slots > 0)
    work = []
    for i in order:
        if work and (len(work) >= limit or (len(work) + 1) * len(ids[i]) > slots):
            yield work
            work = []
        work.append(i)
    if work:
        yield work
