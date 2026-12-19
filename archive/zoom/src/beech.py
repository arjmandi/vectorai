"""Space-delimited blocks reconstruct every normalized quotation on demand."""

from functools import lru_cache

import numpy as np

from .native import extension
from .rowan import LIMIT, check

STRATEGIES = ("endpoint", "every", "peak", "lengths", "overlap", "covered", "all")
STEPS = ("scanned", "peak", "lengths", "overlap", "covered", "all", "empty")


def compile_block(text, pos, normalize):
    check(
        isinstance(text, str)
        and pos.ndim == 2
        and pos.shape[1] == 2
        and pos.dtype.kind in "iu"
        and 1 <= len(pos) <= 384
    )
    check(
        int(pos[0, 0]) >= 0
        and int(pos[-1, 1]) <= len(text)
        and np.all(pos[:, 0] < pos[:, 1])
        and (pos[1:] >= pos[:-1]).all()
    )
    start, stop = pos.T.tolist()
    terms = {}
    pieces = {}
    material = []
    offsets = [0]
    single = []
    middle = []
    steps = []

    def record(a, b):
        s = text[a:b]
        if s in pieces:
            return pieces[s]
        ident = len(offsets) - 1
        pieces[s] = ident
        for word in normalize(s):
            material.append(terms.setdefault(word, len(terms)))
        offsets.append(len(material))
        return ident

    lo = 0
    left = start[0]
    count = 0
    for end in range(len(pos)):
        gap = stop[end] if end + 1 == len(pos) else text.find(" ", stop[end], start[end + 1])
        if gap < 0:
            continue
        right = end + 1
        full = record(left, gap)
        base = len(middle)
        middle.extend(material[offsets[full] : offsets[full + 1]])
        after = len(middle)
        for i in range(lo, right):
            suffix = full if left == start[i] else record(start[i], gap)
            prefix = full if gap == stop[i] else record(left, stop[i])
            steps.append((count, base, after, suffix, prefix, len(single)))
            for j in range(i, min(i + LIMIT, right)):
                single.append(
                    suffix
                    if stop[j] == gap
                    else (prefix if i == j and left == start[i] else record(start[i], stop[j]))
                )
        left = gap + 1
        lo = right
        count += 1
    check(lo == len(pos) and len(steps) == len(pos))
    return tuple(
        np.asarray(x, dtype="i") for x in (steps, middle, material, offsets, single)
    ), tuple(terms)


def engine():
    return extension("beech").Reader()


def prepare(offers, docs, normalize, pages=None, inspect=None):
    numbers = range(len(docs)) if pages is None else pages
    book = engine()
    cache = lru_cache(maxsize=16384)(normalize)
    table = np.full(len(docs), -1, "i")
    for page in numbers:
        a, b = offers.ptr[page : page + 2]
        data, words = compile_block(docs[page], offers.span[a:b], cache)
        table[page] = book.add(*data)
        if inspect is not None:
            inspect(page, book, table[page], data, words)
    cache.cache_clear()
    return book, table


def run(library, offers, temps, method, depth=25):
    check(method in STRATEGIES and temps.shape == (offers.scores.shape[1],))
    n, m, k, _ = offers.scores.shape
    if method == "endpoint":
        # No source table needed. The loaded input already marks all omissions by -inf.
        book = engine()
        rows = np.zeros(n * m, "i")
    else:
        book, index = library
        rows = np.repeat(index[offers.pages], m)
    return book.answer(
        rows, offers.scores.reshape(n * m, k, 2), temps, STRATEGIES.index(method), depth
    ).reshape(n, m, -1)
