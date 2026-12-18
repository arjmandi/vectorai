"""Reference-only history for the same identities, thresholds, overlap and title groups."""

import numpy as np

from .caraway_stats import group_ids
from .guten import check
from .moringa_grade import MEASURES
from .moringa_layout import NAMES
from .moringa_panel import DIRECT, MATCHED, OLDER, PAST, align, summed
from .tarragon_stats import PANELS

COUNT = PAST + len(OLDER) + len(NAMES)
TAIL = len(MEASURES) * (len(OLDER) + len(NAMES)) * 3


def encode(left, right):
    n = len(left)
    check(left.shape == (n, len(MEASURES), len(OLDER), 3))
    check(right.shape == (n, len(MEASURES), len(NAMES), 3))
    check(left.dtype == right.dtype == bool)
    return dict(
        left=np.packbits(left.reshape(n, -1), axis=1),
        right=np.packbits(right.reshape(n, -1), axis=1),
    )


def unpack(d):
    check(set(d) == {"left", "right"})
    n = len(d["left"])
    result = []
    for k, names in (("left", OLDER), ("right", NAMES)):
        m = len(names) * len(MEASURES) * 3
        v = d[k]
        check(v.dtype == np.uint8 and v.shape == (n, (m + 7) // 8))
        b = np.unpackbits(v, axis=1)
        check((b[:, m:] == 0).all())
        result.append(b[:, :m].reshape(n, len(MEASURES), len(names), 3).view(bool))
    return result


def compare(part, past, earlier, recent, d):
    left, right = unpack(d)
    m = past["flags"]
    check(len(left) == len(m))
    check(np.array_equal(earlier["names"][:PAST], past["names"]))
    for h in ("direct", "matched"):
        check(np.array_equal(earlier[h][:PAST], past[h]))
    check(tuple(earlier["names"][PAST:]) == OLDER and tuple(recent["names"]) == NAMES)
    check(np.array_equal(recent["direct"], DIRECT) and np.array_equal(recent["matched"], MATCHED))
    for k, j in zip(PANELS[part], (np.ones(len(m), bool), m, ~m), strict=False):
        g = group_ids(past["groups"][j])
        a = summed(g, [past["head"][j], past["hits"][j], left[j]])
        b = summed(g, [right[j]])
        check(np.array_equal(align(earlier[k], a, b), recent[k]))
        del a, b
    allnames = np.r_[earlier["names"], recent["names"]]
    direct = np.r_[earlier["direct"], DIRECT]
    matched = np.r_[earlier["matched"], MATCHED] & direct
    check(len(set(allnames)) == COUNT == 3146 and direct.sum() == 2378 and matched.sum() == 1459)
    return dict(
        head=past["head"],
        groups=past["groups"],
        flags=m,
        names=allnames,
        direct=direct,
        matched=matched,
        hits=past["hits"],
        left=left,
        right=right,
    )


def full(d, key):
    check(key in MEASURES)
    j = MEASURES.index(key)
    parts = [d["left"][:, j], d["right"][:, j]]
    if j == 0:
        parts.insert(0, d["hits"])
    return np.concatenate(parts, axis=1)
