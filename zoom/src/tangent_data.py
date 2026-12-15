"""Read the earlier study's frozen projections. Archive only new numeric artifacts here."""

import csv
from dataclasses import dataclass

import numpy as np

from .data import CACHE, ROOT
from .tangent import Memory

PREVIOUS = ROOT.parent / "bookfield"
FOLDER = CACHE / "tangent"
BOOKS = ("alice", "oz")
DIMS = {"alice": 36219, "oz": 48546, "wild": 39986, "glass": 40873}
STRENGTH = (0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5)
HEADS = 12
WIDTH = 32
SIZES = (128, 512)


def path(book, which):
    if book not in DIMS or which not in ("q", "k", "v", "hidden"):
        raise ValueError("Check book and channel")
    return PREVIOUS / "tmp" / f"{book}-{which}.npy"


def projection(book, which):
    m = np.load(path(book, which), mmap_mode="r")
    if m.shape != (DIMS[book], HEADS * WIDTH) or m.dtype != np.float16:
        raise ValueError("Unexpected projection table")
    return m


def head(x, h):
    if h not in range(HEADS):
        raise ValueError("Head unavailable")
    return np.ascontiguousarray(x[:, h * WIDTH : (h + 1) * WIDTH], dtype="f")


def original(book, h):
    return Memory(
        head(projection(book, "k"), h), np.zeros(DIMS[book], "f"), head(projection(book, "v"), h)
    )


def prior(book, h):
    with np.load(PREVIOUS / "output" / f"{book}-responses.npz") as f:
        return Memory(f["keys"][h], np.log(f["counts"][h].astype(float)), f["values"][h]).cast()


def calibration(h, train):
    book, n, seed = ("wild", 1024, 316) if train else ("glass", 512, 855)
    x = projection(book, "q")
    sel = np.random.default_rng(seed).choice(len(x), n, replace=False)
    base = head(x[sel], h)
    return np.concatenate((base, 1.5 * base))


def save(file, memories):
    data = {}
    for key, memory in memories.items():
        state = memory.cast()
        data[key + "_k"], data[key + "_b"], data[key + "_v"] = state.k, state.b, state.v
    tmp = file.with_suffix(".stage.npz")
    np.savez(tmp, **data)
    tmp.replace(file)


def load(file):
    with np.load(file, allow_pickle=False) as data:
        names = [s[:-2] for s in data.files if s.endswith("_k")]
        return {s: Memory(data[s + "_k"], data[s + "_b"], data[s + "_v"]) for s in names}


@dataclass(frozen=True)
class Questions:
    q: np.ndarray
    hidden: np.ndarray
    end: np.ndarray
    books: np.ndarray

    def pool(self, values):
        return pool(values, self.end)


def questions():
    rows, hidden, bound, owner = [], [], [0], []
    for b in BOOKS:
        with np.load(FOLDER / f"{b}-probes.npz") as f:
            q, h, ptr = f["q"], f["hidden"], f["ptr"]
        if q.shape != h.shape or len(q) != ptr[-1] or len(ptr) != 37 or (np.diff(ptr) <= 0).any():
            raise ValueError("Invalid question table")
        owner.extend([b] * (len(ptr) - 1))
        rows.append(q)
        hidden.append(h)
        bound.extend((ptr[1:] + bound[-1]).tolist())
    return Questions(
        np.concatenate(rows).astype("f"),
        np.concatenate(hidden).astype("f"),
        np.array(bound),
        np.array(owner),
    )


def pool(x, ptr):
    if ptr[0] != 0 or ptr[-1] != len(x) or np.any(np.diff(ptr) <= 0):
        raise ValueError("Invalid boundaries")
    return np.add.reduceat(x.astype(float), ptr[:-1], axis=0) / np.diff(ptr)[:, None]


def labels(book):
    with (PREVIOUS / "data" / "questions.tsv").open() as stream:
        return [
            set(map(int, r["ids"].split(",")))
            for r in csv.DictReader(stream, delimiter="\t")
            if r["book"] == book
        ]
