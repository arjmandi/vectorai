"""The learned predictor reads a question and an index. The label table stays separate."""

import csv
from dataclasses import dataclass

import numpy as np

from .data import CACHE, OUT, RESULTS, key, squad
from .gather import Map, normalized, pack
from .rowan import TEMP, check
from .rowan_data import DATA, FIT, Source, Stream, destination, digest

HOME = CACHE / "maple"
CHECKPOINT = HOME / "predictor.safetensors"
SEED = 122477
EPOCHS = 6
NAMES = ("start", "end", "influence", "late", "attention")
WEIGHTS = (1.0, 1.0, 0.5, 0.5, 0.25)


def heldout(pilot=False):
    """Use a separate analysis sample with no role in model training or selection."""
    d = squad("check")
    q = Stream.load("check", "query")
    p = Stream.load("check", "doc")
    with np.load(CACHE / "check-rank.npz") as f:
        ids = f["prior"][:, :2]
    choices = sorted(range(len(d.ids)), key=lambda i: key("maple." + d.ids[i]))
    order = np.array(choices[: 16 if pilot else 1024])
    pos = d.labels[order]
    neg = ids[order, (ids[order, 0] == pos).astype(int)]
    check(not (pos == neg).any() and len(set(d.ids[i] for i in order)) == len(order))
    ask = np.repeat(order, 2)
    addr = np.column_stack((pos, neg)).ravel()
    nq = np.diff(q.ptr)[ask]
    nd = np.minimum(np.diff(p.ptr)[addr], 381 - nq)
    check(nd.min() > 0)
    return Source(
        "check", q, p, ask, addr, d.cluster[ask], nq + nd + 3, np.r_[0, np.cumsum(nd + 1)], None
    )


def document_code(states, term, proj):
    """Mirrors the earlier index compression on the training-side CPU arrays."""
    codes = np.empty((len(states), 160), dtype="f2")
    for start in range(0, len(states), 4096):
        sl = slice(start, start + 4096)
        a = states[sl].astype("f")
        a -= a.mean(1, keepdims=True)
        a /= np.sqrt((a * a).mean(1, keepdims=True) + 1.0e-5)
        raw = (a @ proj["doc.weight"].T + proj["doc.bias"]).astype("f2")
        scale = np.maximum(1.0e-4, np.abs(raw).max(1, keepdims=True)).astype("f") / 127
        small = np.rint(raw / scale).clip(-127, 127).astype(np.int8)
        codes[sl, :96] = small.astype("f2") * scale.astype("f2")
        codes[sl, 96:] = normalized(pack(term.forward(states[sl])))
    check(np.isfinite(codes).all())
    return codes


def coordinates(ptr, rows, cap=None):
    lens = ptr[rows + 1] - ptr[rows]
    if cap is not None:
        lens = np.minimum(lens, cap)
    check(lens.min() > 0 and lens.max() <= 384)
    keys = np.arange(int(lens.max()))
    valid = keys < lens[:, None]
    return (ptr[rows, None] + np.where(valid, keys, 0)).astype("i"), valid


@dataclass
class Memory:
    query: np.ndarray
    word: np.ndarray
    qp: np.ndarray
    term: np.ndarray
    gate: np.ndarray
    doc: np.ndarray
    token: np.ndarray
    dp: np.ndarray

    @classmethod
    def load(cls, source):
        from safetensors.numpy import load_file

        k = "tune" if source.name == "pilot" else source.name
        q = source.question
        d = source.passage
        term = Map()
        with np.load(DATA / (k + "_query.npz")) as f:
            check(np.array_equal(f["ptr"], q.ptr) and np.array_equal(f["ids"], q.ids))
            query = f["x"]
            t, g = term.forward(query, True)
        with np.load(DATA / (k + "_doc.npz")) as f:
            check(np.array_equal(f["ptr"], d.ptr) and np.array_equal(f["ids"], d.ids))
            data = document_code(f["x"], term, load_file(str(OUT / "aperture-main.safetensors")))
        return cls(query, q.ids, q.ptr, t.astype("f2"), g.astype("f2"), data, d.ids, d.ptr)

    def inputs(self, ask, addr):
        qi, mask = coordinates(self.qp, ask)
        di, valid = coordinates(self.dp, addr, 381 - mask.sum(1))
        return (
            self.query[qi],
            self.word[qi],
            mask,
            self.term[qi],
            self.gate[qi],
            self.doc[di],
            self.token[di],
            valid,
        )


def targets(values, valid):
    """Two endpoint laws plus the two influence targets and the mean received attention."""
    y = np.asarray(values, dtype="f")
    check(
        y.shape == (*valid.shape, 5)
        and np.isfinite(y).all()
        and valid.dtype == bool
        and valid.any(1).all()
    )
    z = np.where(valid[:, :, None], y[:, :, :2] / TEMP, -np.inf)
    endpoints = np.exp(z - z.max(1, keepdims=True))
    channels = np.where(valid[:, :, None], y[:, :, 2:], 0.0)
    check(np.all(np.abs(channels.sum(1) - 1.0) < 0.002) and (channels >= 0).all())
    all_values = np.concatenate((endpoints, channels), axis=-1)
    return all_values / all_values.sum(1, keepdims=True)


@dataclass
class Training:
    name: str
    memory: Memory
    ask: np.ndarray
    addr: np.ndarray
    lengths: np.ndarray
    ptr: np.ndarray
    raw: np.ndarray

    @classmethod
    def load(cls, name):
        check(name in (*FIT, "tune", "pilot"))
        with (RESULTS / f"rowan_field_{name}.csv").open() as f:
            (record,) = list(csv.DictReader(f))
        file = destination(name)
        check(record["split"] == name and digest(file) == record["sha256"])
        data = Source.make(name)
        with np.load(file) as a:
            check(
                np.array_equal(data.ask, a["question"])
                and np.array_equal(data.addr, a["doc"])
                and np.array_equal(data.ptr, a["ptr"])
            )
            raw = a["value"]
        return cls(name, Memory.load(data), data.ask, data.addr, data.lengths, data.ptr, raw)

    def batches(self, rng=None, size=64):
        lengths = (
            self.lengths if rng is None else self.lengths + rng.normal(0.0, 6.0, len(self.ask))
        )
        order = np.argsort(lengths, kind="stable")
        return [order[k : k + size] for k in range(0, len(order), size)]

    def get(self, ix):
        inputs = self.memory.inputs(self.ask[ix], self.addr[ix])
        valid = inputs[-1]
        check(np.array_equal(np.diff(self.ptr)[ix], valid.sum(1) + 1))
        ind = self.ptr[ix, None] + np.where(valid, np.arange(valid.shape[1]) + 1, 0)
        return inputs, targets(self.raw[ind], valid)
