"""Local forecasts and training targets for two-block passage readers."""

import csv
from dataclasses import dataclass

import numpy as np

from .data import CACHE, RESULTS
from .maple_data import heldout
from .pine import Layout, predict, visible
from .rowan import check
from .rowan_data import DATA, FIT, Source, destination, digest

HOME = CACHE / "pine"
TEMP = 1.35
SEED = 122934


def receipt(k):
    with (RESULTS / f"{k}.csv").open() as f:
        return list(csv.DictReader(f))


def forecast_file(k):
    check(k in (*FIT, "tune", "check"))
    if k == "check":
        return CACHE / "maple" / "check.npz"
    return HOME / (k + ".npz")


def student(pilot):
    return HOME / ("pilot.safetensors" if pilot else "student.safetensors")


def shipment(pilot):
    return HOME / ("tiny.npz" if pilot else "replies.npz")


@dataclass(frozen=True)
class Book:
    data: Source
    ptr: np.ndarray
    pred: np.ndarray

    @classmethod
    def load(cls, k):
        source = heldout() if k == "check" else Source.make(k)
        path = forecast_file(k)
        root = "maple_offers" if k == "check" else "pine_index_" + k
        (r,) = receipt(root)
        check(digest(path) == r["sha256"])
        with np.load(path) as f:
            ptr = f["ptr"]
            check(
                np.array_equal(source.ask, f["ask"])
                and np.array_equal(source.addr, f["addr"])
                and np.array_equal(source.ptr - np.arange(len(source.ptr)), ptr)
            )
            pred = f["pred"]
        check(pred.shape == (ptr[-1], 5) and np.isfinite(pred).all())
        return cls(source, ptr, pred)

    def inputs(self, ix, pack):
        ok = visible(pack.length)
        index = self.ptr[ix, None] + np.where(ok, np.arange(ok.shape[1]), 0)
        check(np.array_equal(np.diff(self.ptr)[ix], pack.length))
        return self.pred[index] * ok[:, :, None]


def bounds(data, labels, spans):
    """Positive endpoints in original document coordinates. A rival is a true null here."""
    check(
        np.array_equal(labels[data.ask[::2]], data.addr[::2])
        and (labels[data.ask[1::2]] != data.addr[1::2]).all()
    )
    gold = np.full((len(data.ask), 2), -1, dtype="i")
    for j in range(0, len(data.ask), 2):
        a, b = spans[data.ask[j], 0]
        if a < 0 or a >= b:
            continue
        lo, hi = data.passage.ptr[data.addr[j] : data.addr[j] + 2]
        offsets = data.passage.slots[lo:hi]
        found = np.flatnonzero((offsets[:, 0] < b) & (offsets[:, 1] > a))
        if len(found) and offsets[found[0], 0] <= a and offsets[found[-1], 1] >= b:
            gold[j] = found[[0, -1]]
    return gold


def supervision(pack, layout, logits, ptr, indices, gold):
    # Recover the teacher's *original* probabilities before masking inaccessible endpoints.
    m = np.arange(pack.length.max() + 1)
    valid = m <= pack.length[:, None]
    base = ptr[indices, None]
    z = logits[base + np.where(valid, m, 0)].astype("f")
    prob = np.where(valid[:, :, None], z / TEMP, -np.inf)
    p = np.exp(prob - prob.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    inner = np.where(layout.offer & (layout.late != 0), layout.late - pack.begin[:, None] + 1, 0)
    check(inner.min() >= 0 and np.all(inner <= pack.length[:, None]))
    sel = np.arange(len(indices))[:, None], inner
    true = z[sel] * layout.offer[:, :, None]
    mass = p[sel] * layout.offer[:, :, None]
    answer = gold[indices]
    target = (inner[:, :, None] == (answer + 1)[:, None, :]) & layout.offer[:, :, None]
    marked = np.where(
        (indices % 2 == 1)[:, None],
        0,
        np.where(
            (answer >= 0).all(1)[:, None] & target.any(1).all(1)[:, None], target.argmax(1), -1
        ),
    ).astype("i")
    check(
        np.isfinite(mass).all()
        and (mass.sum(1) <= 1.00001).all()
        and ((marked >= 0).all(1) == (marked[:, 0] >= 0)).all()
        and (marked[indices % 2 == 1] == 0).all()
    )
    return true, mass, layout.offer, marked


@dataclass(frozen=True)
class Train:
    book: Book
    logits: np.ndarray
    gold: np.ndarray

    @classmethod
    def load(cls, k):
        check(k in (*FIT, "tune"))
        book = Book.load(k)
        data = book.data
        (record,) = receipt("rowan_field_" + k)
        f = destination(k)
        check(record["sha256"] == digest(f))
        with np.load(f) as saved:
            check(
                np.array_equal(saved["ptr"], data.ptr)
                and np.array_equal(saved["question"], data.ask)
                and np.array_equal(saved["doc"], data.addr)
            )
            logits = saved["value"][:, :2].copy()
        with np.load(DATA / (k + "_labels.npz")) as labels:
            gold = bounds(data, labels["labels"], labels["bounds"])
        return cls(book, logits, gold)

    def batch(self, ix, method, rate):
        pack = self.book.data.batch(ix)
        cost = predict(self.book.inputs(ix, pack), pack.length, method, rate)
        policy = Layout.make(pack, cost)
        values = supervision(pack, policy, self.logits, self.book.data.ptr, ix, self.gold)
        return policy, values


def chunks(lengths, rng=None, batch=32):
    ratio = lengths if rng is None else lengths + rng.normal(0.0, 6.0, len(lengths))
    ix = np.argsort(ratio, kind="stable")
    for j in range(0, len(ix), batch):
        yield ix[j : j + batch]
