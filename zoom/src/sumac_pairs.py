"""Assemble the declared supplied pair diagnostics. No gold string goes to the reader."""

from dataclasses import dataclass

import numpy as np

from .address_kernel import kernel
from .data import CACHE, squad
from .hemlock import MODES as PAID
from .pine_data import Book
from .rowan import check
from .rowan_data import DATA, digest
from .sumac_data import Memory, table

SIZES = {"tune": 1024, "check": 1024, "test": 10570, "adv": 3000}
CHANNELS = ("human", "teacher", "mean")
RANKERS = ("source", "peak", "cosine")
PRIMARY = "solve_human_source"
REFERENCES = ("tune", "check")


@dataclass
class Panel:
    name: str
    memory: Memory
    ask: np.ndarray
    addr: np.ndarray
    slots: np.ndarray
    lengths: np.ndarray
    old: Book | None

    @classmethod
    def load(cls, split):
        check(split in SIZES)
        memory = Memory.load(split)
        if split in REFERENCES:
            old = Book.load(split)
            ask, addr = old.data.ask, old.data.addr
            slot = old.data.passage.slots
        else:
            old = None
            d = squad(split)
            with np.load(CACHE / f"{split}-rank.npz") as f:
                ids = f["prior"][:, :2]
            truth = d.labels
            other = ids[np.arange(len(ids)), (truth == ids[:, 0]).astype(int)]
            ask = np.arange(len(truth)).repeat(2)
            addr = np.column_stack([truth, other]).ravel()
            with np.load(DATA / f"{split}_doc.npz") as f:
                slot = f["slots"]
        n = SIZES[split]
        check(np.array_equal(ask[::2], ask[1::2]) and len(set(ask)) == n)
        check(len(ask) == len(addr) == 2 * n and np.all(addr[::2] != addr[1::2]))
        _, nd = memory.lengths(ask, addr)
        check(np.all((nd > 0) & (nd < 384)) and slot.shape == (len(memory.d.token), 2))
        return cls(split, memory, ask, addr, slot, nd, old)

    def sorted(self):
        # Do not let the within-pair ordering determine a batch or a source tie.
        ix = np.lexsort((self.addr, self.ask, self.lengths))
        for j in range(0, len(ix), 128):
            yield ix[j : j + 128]

    def original(self):
        return np.einsum(
            "ij,ij->i",
            self.memory.q.cls[self.ask].astype("f"),
            self.memory.d.cls[self.addr].astype("f"),
        )


def decode(logits, length):
    n, w, c = logits.shape
    check(c == 2 and length.shape == (n,) and np.all((length > 0) & (length <= w)))
    x = np.asarray(logits, dtype="f")
    loc = np.zeros((n, 5), "i")
    loc[:, 0] = np.arange(n)
    loc[:, 1] = 1
    loc[:, 2] = length + 1
    z = kernel().decode(np.pad(x, ((0, 0), (1, 0), (0, 0))), loc, 30)
    mask = np.arange(w)[None, :] < length[:, None]
    norm = np.logaddexp.reduce(np.where(mask[:, :, None], x, -np.inf).astype(float), 1)
    peak = z[:, 3].astype(float) - norm.sum(1)
    check(
        np.all(
            (z[:, 1] >= 0) & (z[:, 1] < z[:, 2]) & (z[:, 2] <= length) & (z[:, 2] - z[:, 1] <= 30)
        )
    )
    return z[:, 1:3].astype("i"), peak


def decisions(value, source, cosine, length, base):
    out = {}
    for channel, t in zip(
        CHANNELS,
        (value[:, :, :2], value[:, :, 3:5], 0.5 * (value[:, :, :2] + value[:, :, 3:5])),
        strict=True,
    ):
        span, peak = decode(t, length)
        for tag, r in zip(RANKERS, (source, peak, cosine), strict=True):
            out[base + "_" + channel + "_" + tag] = np.column_stack([span, r])
    return out


def original(p):
    rows = {}
    if p.name not in REFERENCES:
        return rows
    n = len(p.ask)
    old = p.old
    cosine = p.original()
    loc = np.zeros((n, 3), "d")
    for ix in p.sorted():
        j = np.arange(p.lengths[ix].max())[None, :]
        y = old.pred[old.ptr[ix, None] + np.where(j < p.lengths[ix, None], j, 0), :2]
        bounds, r = decode(np.log(np.maximum(y, 1.0e-30)), p.lengths[ix])
        loc[ix, :2] = bounds
        loc[ix, 2] = r
    rows["maple_peak"] = loc
    rows["maple_cosine"] = np.column_stack([loc[:, :2], cosine])
    path = CACHE / "hemlock" / (p.name + ".npz")
    (r,) = table("hemlock_" + p.name + "_reads")
    check(digest(path) == r["sha256"])
    with np.load(path) as a:
        check(np.array_equal(a["ask"], p.ask) and np.array_equal(a["addr"], p.addr))
        reads = a["answer"]
    for a, r in zip(reads, table("hemlock_" + p.name + "_runs"), strict=True):
        mode = r["mode"]
        check(mode in PAID)
        k = "hemlock_" + mode
        z = np.column_stack([a[:, 1:3], a[:, 3].astype(float) - 0.5 * a[:, 4]])
        check(k not in rows or np.array_equal(rows[k], z))
        rows[k] = z
    check(len(rows) == len(PAID) + 2)
    return rows


def select(a, doc):
    check(a.ndim == 2 and len(a) == len(doc) and len(a) % 2 == 0 and np.isfinite(a).all())
    take = (a[1::2, 2] > a[::2, 2]) | ((a[1::2, 2] == a[::2, 2]) & (doc[1::2] < doc[::2]))
    return 2 * np.arange(len(take)) + take.astype(int)


def inventory(p):
    names = ["solve", "step", "direct"] + ["coarse" + str(i) for i in range(1, 5)]
    out = [b + "_" + a + "_" + k for b in names for a in CHANNELS for k in RANKERS]
    if p in REFERENCES:
        out += ["maple_peak", "maple_cosine"] + ["hemlock_" + k for k in PAID]
    return out
