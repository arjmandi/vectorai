"""Fixed lexical initial conditions and local batches for compact neural readers."""

import csv
from dataclasses import dataclass

import numpy as np

from .edge_data import digest
from .twins_data import ARTIFICIAL, EXTRA, HOME, LENGTH, PASSAGES, QUERY, validate_codes
from .vertex_atlas import V, ids
from .vertex_data import RESULTS, D, N, load, ptr, titles
from .vertex_support import grouped_sum

TABLES = HOME / "tables.npz"


def teaching(name, check=True):
    expected = {"queries": (QUERY + 2 * EXTRA + ARTIFICIAL, N), "passages": (PASSAGES, LENGTH)}
    if name not in expected:
        raise ValueError("Check teaching source")
    with (RESULTS / "twins_bank.csv").open() as f:
        row = next(r for r in csv.DictReader(f) if r["name"] == name)
    path = HOME / (name + ".npy")
    seq = path.with_suffix(".ids.npy")
    if check and (digest(path) != row["targets"] or digest(seq) != row["ids"]):
        raise ValueError("Target bank changed")
    x = np.load(seq, allow_pickle=False)
    y = np.load(path, mmap_mode="r", allow_pickle=False)
    if (
        x.shape != expected[name]
        or x.dtype != np.uint16
        or y.dtype != np.float16
        or y.shape != (*x.shape, D)
    ):
        raise ValueError("Bad bank layout")
    validate_codes(x, name == "passages")
    return x, y


class Average:
    def __init__(self):
        self.weight = np.zeros(V)
        self.total = np.zeros((V, D))

    def add(self, z, y, w):
        if (
            z.ndim != 1
            or not len(z)
            or z.dtype.kind not in "iu"
            or z.min() < 0
            or z.max() >= V
            or y.shape != (len(z), D)
            or not np.isfinite(w)
            or w <= 0
        ):
            raise ValueError("Bad token bank")
        self.weight += w * np.bincount(z, minlength=V)
        for j in range(0, len(z), 131072):
            s = slice(j, j + 131072)
            x = y[s].astype(float)
            if not np.isfinite(x).all():
                raise ValueError("Bad observation")
            self.total += w * grouped_sum(z[s], x, V)

    def value(self):
        mu = self.total / np.where(self.weight > 0, self.weight, 1)[:, None]
        mu[self.weight == 0] = self.total.sum(0) / self.weight.sum()
        if not np.isfinite(mu).all() or np.max(np.linalg.norm(mu, axis=1)) > 1.001:
            raise ValueError("Invalid average")
        return mu.astype("<f2")


def train_panels(books):
    if not books or len(books) != len(set(books)) or not set(books) <= set(titles("train")):
        raise ValueError("Distinct training sources required")


def build(books, drop_questions=()):
    train_panels(books)
    train_panels(tuple(drop_questions) or books)
    if set(books) & set(drop_questions):
        raise ValueError("Overlapping train and diagnostic titles")
    q = Average()
    d = Average()
    x, y = teaching("queries")
    first = QUERY + 2 * EXTRA
    take = mask_questions(drop_questions)
    for begin, end, w in [(0, QUERY, 4.0), (QUERY, first, 1.0), (first, len(x), 0.35)]:
        m = slice(begin, end)
        # Exclude exact questions from a held-out training book only.
        if begin == 0:
            z = x[m][take[:QUERY]]
            u = y[m][take[:QUERY]]
        else:
            z = x[m]
            u = y[m]
        q.add(z.ravel(), u.reshape(-1, D), w)
    x, y = teaching("passages")
    d.add(x.ravel(), y.reshape(-1, D), 0.25)
    for b in books:
        d.add(ids(b), load(b), 1.0)
    return q, d


def mask_questions(drop):
    if not set(drop) <= set(titles("train")):
        raise ValueError("Unknown training title")
    mask = np.ones(QUERY + 2 * EXTRA + ARTIFICIAL, dtype=bool)
    if drop:
        start = 0
        for b in titles("train"):
            size = len(load(b, "ask"))
            if b in drop:
                mask[start : start + size] = False
            start += size
        if start != QUERY:
            raise ValueError("Wrong pilot boundary")
    return mask


@dataclass
class Panel:
    ids: np.ndarray
    y: np.ndarray
    ptr: np.ndarray

    def __post_init__(self):
        if (
            self.ids.ndim != 1
            or len(self.ids) < 1
            or self.ids.dtype != np.uint16
            or self.y.dtype != np.float16
            or self.y.shape != (len(self.ids), D)
            or self.ids.max() >= V
            or self.ptr.ndim != 1
            or len(self.ptr) < 2
            or self.ptr.dtype.kind not in "iu"
            or self.ptr[0] != 0
            or self.ptr[-1] != len(self.ids)
            or np.min(np.diff(self.ptr.astype(np.int64))) < 3
            or np.max(np.diff(self.ptr.astype(np.int64))) > 300
        ):
            raise ValueError("Check packed targets")
        self.size = np.diff(self.ptr).astype("i")

    def get(self, which):
        if (
            which.ndim != 1
            or not len(which)
            or which.dtype.kind not in "iu"
            or which.min() < 0
            or which.max() >= len(self.size)
        ):
            raise ValueError("Invalid training rows")
        count = self.size[which]
        j = np.arange(count.max())[None, :]
        use = j < count[:, None]
        indexes = np.where(use, self.ptr[which, None] + j, 0)
        return np.where(use, self.ids[indexes], 0), self.y[indexes], use

    def batches(self, order, capacity, rng):
        if (
            order.ndim != 1
            or not len(order)
            or order.dtype.kind not in "iu"
            or order.min() < 0
            or order.max() >= len(self.size)
            or capacity < 300
        ):
            raise ValueError("Invalid sample order")
        a = rng.permutation(order)
        a = a[np.argsort(self.size[a], kind="stable")]
        batches = []
        # Work backwards so that the maximum active size is known.
        while len(a):
            k = capacity // int(self.size[a[-1]])
            batches.append(a[-k:])
            a = a[:-k]
        return [batches[i] for i in rng.permutation(len(batches))]


def question_data():
    x, y = teaching("queries")
    return Panel(x.ravel(), y.reshape(-1, D), np.arange(len(x) + 1, dtype=np.int64) * N)


def passage_data(b):
    train_panels([b])
    return Panel(ids(b), load(b), ptr(b))


def tables():
    with (RESULTS / "twins_tables.csv").open() as f:
        (row,) = csv.DictReader(f)
    if digest(TABLES) != row["sha256"]:
        raise ValueError("Wrong lexical table")
    with np.load(TABLES, allow_pickle=False) as z:
        a, b = z["queries"], z["passages"]
    if any(v.shape != (V, D) or v.dtype != np.float16 or not np.isfinite(v).all() for v in (a, b)):
        raise ValueError("Check base tables")
    return a, b
