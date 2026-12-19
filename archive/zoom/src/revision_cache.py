"""Numeric archives for a blind choice and subsequent independent evaluation."""

import numpy as np

from .enumeration import normalize
from .enumeration_addresses import encode, unpack
from .revision_area import METHODS, Menu


def pack(proposals, estimated):
    if not proposals or len(proposals) != len(estimated):
        raise ValueError("Check number of proposals")
    for a, b in zip(proposals, estimated, strict=True):
        if a.names != b.names or a.addresses != b.addresses:
            raise ValueError("Reordered candidates")
    ptr, addresses = encode([r.addresses for r in proposals])
    empty = np.array([[r.e for r in table] for table in (proposals, estimated)])
    prob = np.stack([np.concatenate([r.p for r in table]) for table in (proposals, estimated)])
    return dict(ptr=ptr, addresses=addresses, empty=empty, prob=prob)


def restore(archive, surfaces):
    n = len(surfaces)
    ptr = archive["ptr"]
    locations = unpack(ptr, archive["addresses"], n)
    empty, prob = archive["empty"], archive["prob"]
    if empty.shape != (2, n) or prob.shape != (2, ptr[-1]):
        raise ValueError("Incomplete proposals")
    raw, cal = [], []
    for i, (surface, addr) in enumerate(zip(surfaces, locations, strict=True)):
        names = tuple(map(normalize, surface.decode(addr)))
        for j, out in enumerate((raw, cal)):
            out.append(Menu(names, addr, prob[j, ptr[i] : ptr[i + 1]], empty[j, i]))
    return raw, cal


def priorities(signals, key):
    if set(signals) != set(METHODS) or not np.array_equal(np.sort(key), np.arange(len(key))):
        raise ValueError("Missing or repeated rank key")
    orders = {}
    for name in METHODS:
        v = signals[name]
        if (
            v.shape != key.shape
            or np.any(np.isnan(v))
            or np.any(np.isposinf(v))
            or (name != "gap" and not np.isfinite(v).all())
        ):
            raise ValueError("Check priorities")
        orders[name] = np.lexsort((key, -v)).astype("i")
    return orders


def save(path, inventory, values):
    temp = path.with_suffix(".stage.npz")
    np.savez(temp, index=inventory, **values)
    temp.replace(path)
