"""Verify the mapping from a book and a question to one immutable response per prompt."""

from hashlib import sha256

import numpy as np

from .freesia import MAX_NEW
from .guten import check

LEGACY = "azalea.joint_exact_100_50__coupled"
PRIMARY = "magnolia.integral_exact_100_0__coupled"


def identity(seq):
    return sha256(np.asarray(seq, dtype="<u4").tobytes()).hexdigest()


def tokens(data):
    return np.array([identity(s) for s in data.ids], dtype="S64")


def schedule(data, previous=None):
    signatures = tokens(data)
    index = {}
    if previous is not None:
        index = dict(
            zip(
                zip(previous["question"], previous["signature"], strict=True),
                previous["answers"],
                strict=True,
            )
        )
        check(len(index) == len(previous["answers"]))
    table = np.full((len(data.ids), MAX_NEW), -1, dtype="i")
    keys = list(zip(data.question, signatures, strict=True))
    check(len(set(keys)) == len(keys))
    for j, key in enumerate(keys):
        if key in index:
            table[j] = index[key]
    return np.flatnonzero(table[:, 0] < 0), table, signatures


def validate(table):
    check(table.ndim == 2 and table.shape[1] == MAX_NEW and (table[:, 0] >= 0).all())
    check((table >= -1).all() and (table < 32128).all())
    active = table >= 0
    check((table[:, 1:][(~active[:, :-1]) | (table[:, :-1] == 1)] == -1).all())
    check(np.array_equal(~active[:, 1:], ~active[:, :-1] | (table[:, :-1] == 1)))
    lengths = active.sum(1)
    capped = table[np.arange(len(table)), lengths - 1] != 1
    check(((lengths == MAX_NEW) | ~capped).all())
    return lengths, capped


def panel(data, table, signatures):
    lengths, capped = validate(table)
    check(len(data.ids) == len(table) and np.array_equal(tokens(data), signatures))
    shape = data.lookup.shape
    check(
        shape == (30, len(data.names), 3)
        and np.array_equal(np.unique(data.lookup), np.arange(len(table)))
    )
    return dict(
        names=np.asarray(data.names),
        lookup=data.lookup,
        question=data.question,
        signature=signatures,
        answers=table,
        size=data.size,
        pieces=data.pieces,
        inlen=np.array(list(map(len, data.ids)), "i"),
        outlen=lengths,
        capped=capped,
    )


def verify(data, stored):
    actual = panel(data, stored["answers"], stored["signature"])
    check(
        set(actual) == set(stored) and all(np.array_equal(x, stored[k]) for k, x in actual.items())
    )
