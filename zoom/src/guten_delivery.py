"""Materialize the three quotations from addresses in the unmodified book."""

import numpy as np

from .guten import WIDTHS, check, nested


def deliver(shelf, starts):
    check(starts.ndim == 2 and nested(starts, shelf.n).all())
    q = []
    for row in starts.tolist():
        displays = []
        for i, k in zip(row, WIDTHS, strict=True):
            displays.append(
                tuple(
                    (int(c), int(a), int(b), s.encode("utf-8"))
                    for c, a, b, s in shelf.window(i, i + k)
                )
            )
        q.append(tuple(displays))
    return q


def verify(shelf, starts, payload):
    ids = 0
    size = 0
    words = 0
    for row, views in zip(starts, payload, strict=True):
        for i, w, pieces in zip(row, WIDTHS, views, strict=True):
            next_word = i
            for j, a, b, s in pieces:
                check(a == next_word and a < b and 0 <= j < len(shelf.chunks))
                check(
                    s.decode("utf-8") == shelf.cut(j, a, b)
                    and len(s.decode("utf-8").split()) == b - a
                )
                ids += 1
                words += b - a
                size += len(s)
                next_word = b
            check(next_word == i + w)
    check(words == len(starts) * sum(WIDTHS))
    return dict(pieces=ids, bytes=size, words=words, addresses=np.asarray(starts, "i4").nbytes)
