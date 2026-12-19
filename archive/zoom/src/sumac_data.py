"""Reader inputs independent of grades and a separate training-only pair builder."""

import csv
from dataclasses import dataclass

import numpy as np

from .data import CACHE, RESULTS
from .maple_data import targets
from .rowan import check
from .rowan_data import DATA, FIT, Source, destination, digest

HOME = CACHE / "sumac"
SEED = 804021
EPOCHS = 6
N = 32


def checkpoint(mode):
    return HOME / (mode + ".safetensors")


def table(stem):
    with (RESULTS / f"{stem}.csv").open() as f:
        return list(csv.DictReader(f))


@dataclass
class Tokens:
    x: np.ndarray
    token: np.ndarray
    ptr: np.ndarray
    cls: np.ndarray

    @classmethod
    def load(cls, split, kind):
        with np.load(DATA / f"{split}_{kind}.npz") as f:
            out = cls(f["x"], f["ids"], f["ptr"], f["pooled"])
        out.verify()
        return out

    def verify(self):
        check(self.x.shape == (len(self.token), 384) and self.cls.shape == (len(self.ptr) - 1, 384))
        check(
            self.ptr[0] == 0 and self.ptr[-1] == len(self.token) and (np.diff(self.ptr) > 0).all()
        )
        check(np.isfinite(self.x).all() and np.isfinite(self.cls).all() and (self.token >= 0).all())

    def length(self, v):
        return self.ptr[v + 1] - self.ptr[v]

    def rows(self, v, n, unit):
        check((n > 0).all() and np.all(n <= self.length(v)))
        size = int((int(n.max()) + unit - 1) // unit * unit)
        offset = np.arange(size, dtype="i")
        mask = offset < n[:, None]
        j = self.ptr[v, None] + np.where(mask, offset, 0)
        return self.x[j], self.token[j], mask


@dataclass
class Memory:
    q: Tokens
    d: Tokens

    @classmethod
    def load(cls, split):
        return cls(Tokens.load(split, "query"), Tokens.load(split, "doc"))

    def lengths(self, ask, addr):
        qlen = self.q.length(ask)
        return qlen, np.minimum(self.d.length(addr), 381 - qlen)

    def inputs(self, ask, addr):
        check(ask.shape == addr.shape and ask.ndim == 1 and np.all(ask >= 0) and np.all(addr >= 0))
        nq, nd = self.lengths(ask, addr)
        q = self.q.rows(ask, nq, 4)
        d = self.d.rows(addr, nd, 16)
        cosine = np.einsum("ij,ij->i", self.q.cls[ask].astype("f"), self.d.cls[addr].astype("f"))
        return *q, *d, cosine


def endpoints(slots, p, length, bounds):
    """Return minimal covering WordPieces, or a marker outside any valid range."""
    n = len(p)
    check(bounds.shape == (n, 2) and len(length) == n)
    result = np.full((n, 2), -1, dtype="i")
    for j, (i, k, (a, b)) in enumerate(zip(p, length, bounds, strict=True)):
        if a < 0 or b <= a:
            continue
        row = slots[i : i + k]
        left = np.searchsorted(row[:, 1], a, side="right")
        right = np.searchsorted(row[:, 0], b, side="left") - 1
        if (
            left <= right < k
            and row[left, 0] <= a < row[left, 1]
            and row[right, 0] < b <= row[right, 1]
        ):
            result[j] = left, right
    return result


@dataclass
class Examples:
    split: str
    memory: Memory
    ask: np.ndarray
    addr: np.ndarray
    ptr: np.ndarray
    raw: np.ndarray
    gold: np.ndarray
    length: np.ndarray

    @classmethod
    def load(cls, name):
        check(name in (*FIT, "tune", "pilot"))
        split = "tune" if name == "pilot" else name
        source = Source.make(name)
        memory = Memory.load(split)
        for t, old in ((memory.q, source.question), (memory.d, source.passage)):
            check(np.array_equal(t.ptr, old.ptr) and np.array_equal(t.token, old.ids))
        (record,) = table("rowan_field_" + name)
        file = destination(name)
        check(record["split"] == name and digest(file) == record["sha256"])
        with np.load(file) as f:
            check(
                np.array_equal(f["ptr"], source.ptr)
                and np.array_equal(f["doc"], source.addr)
                and np.array_equal(f["question"], source.ask)
            )
            y = f["value"]
        _, length = memory.lengths(source.ask, source.addr)
        check(np.array_equal(np.diff(source.ptr), length + 1) and y.shape == (source.ptr[-1], 5))
        ask, addr = source.ask, source.addr
        check(np.array_equal(ask[::2], ask[1::2]))
        with np.load(DATA / f"{split}_labels.npz") as f:
            true = f["labels"][ask]
            bounds = f["bounds"][ask[::2], 0]
            check(np.array_equal(true[::2], addr[::2]) and np.all(true[1::2] != addr[1::2]))
        gold = np.full((len(ask), 2), -1, dtype="i")
        gold[::2] = endpoints(source.passage.slots, memory.d.ptr[addr[::2]], length[::2], bounds)
        return cls(name, memory, ask, addr, source.ptr, y, gold, length)

    def batches(self, rng=None):
        """Shuffle full questions, then independently swap sides within each pair."""
        sizes = self.length.reshape((-1, 2)).max(1)
        if rng is not None:
            sizes = sizes + rng.normal(0, 8, len(sizes))
        ordered = np.argsort(sizes, kind="stable")
        ix = ordered[:, None] * 2 + np.arange(2)
        if rng is not None:
            swap = rng.integers(0, 2, size=len(ordered)).astype(bool)
            ix[swap] = ix[swap, ::-1]
        return [ix[j : j + N].ravel() for j in range(0, len(ordered), N)]

    def get(self, ix):
        x = self.memory.inputs(self.ask[ix], self.addr[ix])
        good = x[5]
        check(np.array_equal(self.length[ix], good.sum(1)))
        k = np.arange(good.shape[1])
        ind = self.ptr[ix, None] + np.where(good, k + 1, 0)
        teacher = targets(self.raw[ind], good)
        left, right = self.gold[ix].T
        human = np.stack(
            [left[:, None] == k, right[:, None] == k, (left[:, None] <= k) & (k <= right[:, None])],
            -1,
        ).astype("f")
        human /= np.maximum(1, human.sum(1, keepdims=True))
        check(not np.any(human[~good]))
        hit = (ix % 2 == 0).astype("f")
        check(np.all(hit.reshape(-1, 2).sum(1) == 1))
        return x, (human, teacher, hit)


def order(pool, rng):
    work = [(data, ix) for data in pool for ix in data.batches(rng)]
    rng.shuffle(work)
    return work
