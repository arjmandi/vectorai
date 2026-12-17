"""Every enclosed subaperture has a real, independent reading of its own."""

from hashlib import sha256

import numpy as np

from .gardenia import Cells, cores
from .guten import check
from .guten_joint import Call


def verify(pairs):
    check(len(pairs) > 0 and pairs.ndim == 2 and pairs.shape[1] == 2)
    s = set(map(tuple, pairs.tolist()))
    check(len(s) == len(pairs))
    for a, b in s:
        check(a >= 0 and 1 <= b - a <= 3)
        if b > a + 1:
            check((a, b - 1) in s and (a + 1, b) in s)


def geometry(shelf, g, d):
    cells = Cells.make(shelf, g, 1, 32)
    seq = []
    for region in cores(d, 12):
        active = cells.active(region, 1)
        p = cells.intervals(active, 3)
        verify(p)
        seq.append(p)
    pairs = np.concatenate(seq)
    pointer = np.cumsum([0, *map(len, seq)])
    spans = cells.limits[pairs]
    check((np.diff(spans)[:, 0] <= 96).all())
    return dict(
        pairs=pairs.astype("i"),
        ptr=pointer.astype("i"),
        intervals=spans.astype("i"),
        limits=cells.limits.astype("i"),
    )


def issue(shelf, questions, stored, t):
    bookptr = stored["ptr"]
    check(len(questions) + 1 == len(bookptr))
    calls = []
    prompts = []
    sig = sha256()
    for i, question in enumerate(questions):
        for a, b in stored["intervals"][bookptr[i] : bookptr[i + 1]]:
            j = int(shelf.parent[shelf.right.searchsorted(a, "right")])
            text = shelf.cut(j, a, b)
            check(
                len(text.split()) == b - a
                and text == shelf.chunks[j][shelf.begin[a] : shelf.end[b - 1]]
            )
            calls.append(Call(len(calls), j, int(a), int(b)))
            prompts.append((question, text))
            for part in (question, text):
                raw = part.encode()
                sig.update(len(raw).to_bytes(8, "little"))
                sig.update(raw)
    for c, v in zip(calls, t.encode_batch(prompts), strict=True):
        c.encoding = v
        check(c.length > 0 and 0 in v.sequence_ids and 1 in v.sequence_ids)
        sig.update(np.asarray([c.length, *v.ids], "<u4").tobytes())
    return calls, sig.hexdigest()


def batches(calls):
    order = np.argsort([c.length for c in calls], kind="stable")
    i = 0
    while i < len(calls):
        stop = min(len(order), i + 32)
        while stop > i + 1 and calls[order[stop - 1]].length * (stop - i) > 3072:
            stop -= 1
        yield [calls[k] for k in order[i:stop]]
        i = stop
