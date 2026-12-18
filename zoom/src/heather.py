"""Unmarked source-first prompts and audit of a shared question-independent prefix."""

from dataclasses import dataclass

import numpy as np

from .guten import WORD, check
from .tamarind import fingerprint

DEPTHS = (1, 3, 5, 8, 10, 20)
LEAD = "Context:\n"
END = "\nQuestion:"
FIXED = "Please repeat the context."


def tokens(t, s):
    e = t.encode(s, add_special_tokens=False)
    check(t.decode(e.ids, skip_special_tokens=False) == s)
    ids = np.asarray(e.ids, "i")
    check(ids.ndim == 1 and len(ids) > 0 and 0 <= ids.min() and ids.max() < 151643)
    return ids


def positions(text, offsets):
    # A model token made entirely of spaces has no lexical address.
    intervals = np.array([w.span() for w in WORD.finditer(text)], "i")
    parts = np.array(offsets, "i")
    check(len(intervals) > 0 and parts.ndim == 2 and parts.shape[1] == 2)
    a, b = parts.T
    check((a >= 0).all() and (b <= len(text)).all() and (a < b).all())
    start, end = intervals.T
    first = np.searchsorted(end, a, "right")
    last = np.searchsorted(start, b, "left")
    check((first <= last).all() and (last - first <= 1).all())
    address = np.where(first < last, first, -1).astype("i")
    hit = address[address >= 0]
    check(np.array_equal(np.unique(hit), np.arange(len(start))))
    return address


@dataclass
class Source:
    ids: np.ndarray
    token: np.ndarray
    left: int
    count: int

    @classmethod
    def make(cls, t, text, front, ending):
        enc = t.encode(text, add_special_tokens=False)
        check(t.decode(enc.ids, skip_special_tokens=False) == text)
        address = positions(text, enc.offsets)
        seq = np.concatenate([front, np.array(enc.ids, "i"), ending])
        check(t.decode(seq.tolist(), skip_special_tokens=False) == LEAD + text + END)
        check(seq.min() >= 0 and seq.max() < 151643)
        return cls(seq, address, len(front), len(text.split()))


def prompts(t, book, ranks):
    check(len(book.questions) == len(ranks))
    check(0 <= ranks.min() <= ranks.max() < len(book.chunks))
    check(all(len(set(row)) == len(row) for row in ranks))
    front, ending = tokens(t, LEAD), tokens(t, END)
    tasks = [tokens(t, " " + s) for s in [FIXED, *book.questions]]
    bank = {int(i): Source.make(t, book.chunks[i], front, ending) for i in np.unique(ranks)}
    return bank, tasks


def census(bank, tasks, ranks, depth):
    take = ranks[:, :depth]
    check(take.shape == (len(tasks) - 1, depth))
    keys, counts = np.unique(take, return_counts=True)
    lengths = np.array([len(bank[i].ids) for i in keys], "i8")
    n = np.array([bank[i].count for i in keys], "i8")
    parts = np.array([len(bank[i].token) for i in keys], "i8")
    q = np.array(list(map(len, tasks)), "i8")
    ids = fingerprint(take, *tasks, *(x for j in keys for x in (bank[j].ids, bank[j].token)))
    return dict(
        depth=depth,
        queries=len(take),
        pairs=take.size,
        unique=len(keys),
        words=int(n @ counts),
        unique_words=int(n.sum()),
        source_tokens=int(parts @ counts),
        unique_tokens=int(parts.sum()),
        prefill=int(lengths @ counts),
        shared=int(lengths.sum()),
        fixed=int(q[0] * len(keys)),
        questions=int(q[1:].sum() * depth),
        pmax=int(lengths.max()),
        qmax=int(q.max()),
        reuse=int(counts.max()),
        omitted=int(sum((bank[j].token < 0).sum() for j in keys)),
        sha=ids,
    )
