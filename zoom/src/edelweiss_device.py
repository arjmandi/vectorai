"""Make shape a deterministic function of the request. No labels or grouping by edits."""

import numpy as np

from .guten import check
from .myrtle import batches


def stream(minimum, subset, seed=None):
    rng = None if seed is None else np.random.default_rng(seed)
    for w in np.unique(minimum):
        ids = np.flatnonzero((minimum == w) & subset)
        if rng is not None:
            rng.shuffle(ids)
        for t in range(0, len(ids), 16):
            ix = ids[t : t + 16]
            slots = np.arange(16)
            if rng is not None:
                rng.shuffle(slots)
            out = np.empty(16, int)
            out[slots] = np.resize(ix, 16)
            yield out, slots[: len(ix)]


def archived(s):
    length = s.panel.length
    for start, stop in ((0, s.base), (s.base, len(length))):
        for ix in batches(length[start:stop]):
            ids = start + ix
            keep = np.flatnonzero(~s.redo[ids])
            if len(keep):
                check(len(ids) == 16)
                yield ids, keep


def note(book, ids, slots):
    ordered = np.sort(ids)
    for slot in slots:
        j = ids[slot]
        check(book[j] is None)
        book[j] = int(slot), tuple(map(int, ordered))


def canonical(s, old, run):
    """Reuse only that row's own archived score if its shape is already canonical."""
    need = s.redo
    w = s.minimum
    n = len(need)
    check(old.shape == (n, 3) and np.isfinite(old).all())
    records = [None] * n
    for ids, slots in archived(s):
        note(records, ids, slots)
    result = old.copy()
    result[need] = np.nan
    for ids, slots in stream(w, need):
        note(records, ids, slots)
        x, mask = s.panel.inputs(ids)
        check(x.shape == (16, w[ids[0]]) and (w[ids] == x.shape[1]).all())
        result[ids[slots]] = run(x, mask)[slots]
    check(all(r is not None for r in records) and np.isfinite(result).all())
    return result, records


def challenge(s, run, seed=948930):
    n = len(s.width)
    records = [None] * n
    z = np.full((n, 3), np.nan, "f")
    w = s.minimum
    for ids, slots in stream(w, np.ones(n, bool), seed):
        note(records, ids, slots)
        x, mask = s.panel.inputs(ids)
        check(x.shape == (16, w[ids[0]]) and (w[ids] == x.shape[1]).all())
        z[ids[slots]] = run(x, mask)[slots]
    check(all(r is not None for r in records) and np.isfinite(z).all())
    return z, records


def compare(x, y):
    check(x.shape == y.shape and x.shape[-1] == 3 and np.isfinite(x).all() and np.isfinite(y).all())
    gap = abs(x.astype("d") - y)
    flips = x.argmax(-1) != y.argmax(-1)
    margin = np.diff(np.sort(x.astype("d"))[..., -2:], axis=-1)[..., 0]
    check((margin[flips] <= 2 * gap.max(-1)[flips]).all())
    return dict(
        n=flips.size,
        changed=int((gap.max(-1) > 0).sum()),
        different=int(flips.sum()),
        max_logit=float(gap.max(initial=0)),
        max_flipped_margin=float(margin[flips].max(initial=0)),
    )
