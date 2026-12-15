"""Changes in original source coordinates can be hidden by stable aggregate overlaps."""

import numpy as np


def mapped(ids, display):
    q = np.asarray(ids)
    m = np.asarray(display)
    if q.ndim != 2 or q.dtype.kind not in "iu" or not q.size or m.ndim != 3 or m.dtype != bool:
        raise ValueError("Check source address matrix and per-level membership")
    if m.shape[0] != q.shape[0] or m.shape[2] != q.shape[1] or m.shape[1] < 1:
        raise ValueError("Incompatible display")
    if (np.diff(np.sort(q, axis=1).astype("i8"), axis=1) == 0).any():
        raise ValueError("Repeated address")
    return [[frozenset(row[keep]) for keep in show] for row, show in zip(q, m, strict=True)]


def compare(first, second):
    if not first or len(first) != len(second):
        raise ValueError("Unaligned request lists")
    old = new = retained = switched = changes = 0
    ratios = []
    for a, b in zip(first, second, strict=True):
        if not a:
            raise ValueError("No views")
        touched = False
        for u, v in zip(a, b, strict=True):
            diff = u != v
            touched |= diff
            changes += int(diff)
            old += len(u)
            new += len(v)
            retained += len(u & v)
            ratios.append(len(u & v) / max(1, len(u | v)) if u or v else 1.0)
        switched += int(touched)
    return dict(
        n=len(first),
        changed=switched,
        views=len(ratios),
        changed_views=changes,
        old=old,
        new=new,
        retained=retained,
        lost=old - retained,
        added=new - retained,
        overlap=float(np.mean(ratios)),
    )


def prefixes(q, current):
    if q.shape != current.shape or q.ndim != 2:
        raise ValueError("Incompatible rankings")
    for k in (8, 32, 512):
        if k <= q.shape[1]:
            mask = np.broadcast_to(np.arange(q.shape[1]) < k, (len(q), 1, q.shape[1]))
            yield dict(
                k=k,
                ordered=np.sum((q[:, :k] != current[:, :k]).any(1)),
                **compare(mapped(q, mask), mapped(current, mask)),
            )
