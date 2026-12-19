"""Coordinates into the original article and reversible numeric records for answer lists."""

from dataclasses import dataclass

import numpy as np

from .enumeration import Request, normalize


@dataclass(frozen=True)
class Surface:
    text: str
    start: tuple
    stop: tuple

    @classmethod
    def from_request(cls, x):
        if not isinstance(x, Request):
            raise TypeError("Only inference inputs here")
        a, b = [], []
        pos = 0
        for word in x.words:
            a.append(pos)
            pos += len(word)
            b.append(pos)
            pos += 1
        return cls(" ".join(x.words), tuple(a), tuple(b))

    def convert(self, choices):
        out = []
        for i, j in choices:
            if not 0 <= i < j <= len(self.start):
                raise ValueError("Invalid selected words")
            out.append((self.start[i], self.stop[j - 1]))
        return tuple(out)

    def decode(self, spans):
        if any(not 0 <= a <= b <= len(self.text) for a, b in spans):
            raise ValueError("Address outside text")
        return [self.text[a:b] for a, b in spans]

    def names(self, spans):
        """One representative location per name. Keep the first in source order."""
        out = {}
        for edge, text in zip(spans, self.decode(spans), strict=True):
            k = normalize(text)
            if k not in out or edge < out[k]:
                out[k] = edge
        return out


def overlaps(spans):
    right = -1
    for a, b in sorted(spans):
        if a < right:
            return True
        right = b
    return False


def encode(replies):
    ptr = [0]
    flat = []
    for spans in replies:
        for i, j in spans:
            if not 0 <= i <= j < 1 << 31 or int(i) != i or int(j) != j:
                raise ValueError("Address outside codec")
            flat.append((int(i), int(j)))
        ptr.append(len(flat))
    if len(flat) >= 1 << 31:
        raise ValueError("Too many answers")
    return np.asarray(ptr, "i"), np.asarray(flat, "i").reshape((-1, 2))


def unpack(ptr, flat, size):
    if (
        ptr.shape != (size + 1,)
        or ptr.dtype.kind != "i"
        or flat.dtype.kind != "i"
        or flat.shape != (len(flat), 2)
        or ptr[0] != 0
        or ptr[-1] != len(flat)
        or np.any(ptr[1:] < ptr[:-1])
        or np.any(flat[:, 1] < flat[:, 0])
        or np.any(flat[:, 0] < 0)
    ):
        raise ValueError("Invalid reply block")
    pairs = list(map(tuple, flat.tolist()))
    return [tuple(pairs[a:b]) for a, b in zip(ptr[:-1], ptr[1:], strict=True)]


def save(path, records, inventory):
    n = len(next(iter(records.values())))
    fields = dict(names=list(records), inventory=inventory, n=n)
    for k, replies in records.items():
        if not k.replace("_", "").isalnum() or len(replies) != n:
            raise ValueError("Missing or invalid reply")
        fields[k + "_ptr"], fields[k + "_span"] = encode(replies)
    tmp = path.with_suffix(".stage.npz")
    np.savez_compressed(tmp, **fields)
    tmp.replace(path)


def load(path, inventory, n):
    with np.load(path, allow_pickle=False) as archive:
        if str(archive["inventory"]) != inventory or int(archive["n"]) != n:
            raise ValueError("Unexpected requests")
        names = archive["names"].tolist()
        if len(set(names)) != len(names):
            raise ValueError("Duplicate policy")
        return {k: unpack(archive[k + "_ptr"], archive[k + "_span"], n) for k in names}
