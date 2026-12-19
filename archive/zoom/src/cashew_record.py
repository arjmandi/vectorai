"""Build the two compact codes and the contextual state with one document encoder pass."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from . import aperture, fir_device, gather, gather_model, queue_live, rescue_model
from . import squadshifts_device as device
from .cashew import Parameters, bill
from .guten import check
from .index import pack
from .library import serialize
from .overtake import Reader
from .rescue import Mixed
from .sumac_data import Memory, Tokens
from .yew import memory

STATE = "context.npy"
POOLED = "pooled.npy"


def unpack(blocks, ptr):
    """Undo length sorting. A document starts after its first special token."""
    n = np.diff(ptr)
    order = np.argsort(n, kind="stable")
    z = np.empty((ptr[-1], 384), "f2")
    offset = 0
    for block in blocks:
        ids = order[offset : offset + len(block)]
        check(
            len(ids) == len(block)
            and block.shape[2] == 384
            and (n[ids] + 2 <= block.shape[1]).all()
        )
        for i, j in enumerate(ids):
            z[ptr[j] : ptr[j + 1]] = block[i, 1 : n[j] + 1]
        offset += len(ids)
    check(offset == len(n))
    return z


class Writer(fir_device.Writer):
    def __init__(self, head, worker):
        super().__init__(head, worker)
        self.hidden = []

    def document(self, mid):
        u = self.base.document(mid)
        mx.eval(u, mid)
        x = np.array(mid)
        check(x.dtype == np.float16)
        self.chunks.append(self.worker.submit(self.project, x))
        self.hidden.append(x)
        return u


def write(folder, nets, docs):
    encoder, _, head = nets
    folder.mkdir(exist_ok=False, parents=True)
    with ThreadPoolExecutor(1) as pool:
        obj = Writer(head, pool)
        bank = aperture.encode(encoder, obj, docs, "doc", batch=24)
        serialize(docs, None, folder / device.FILES[0], codes=pack(bank.pooled))
        aperture.save(bank, folder / device.FILES[1], 8)
        np.save(folder / device.FILES[2], obj.terms(bank))
        np.save(folder / STATE, unpack(obj.hidden, bank.ptr))
        np.save(folder / POOLED, bank.pooled.astype("f2"))
    files = (*device.FILES, STATE, POOLED)
    size = sum((folder / k).stat().st_size for k in files)
    extra = sum((folder / k).stat().st_size for k in (STATE, POOLED))
    check(extra - bill(len(bank.token), len(docs)) in range(1, 1025))
    return size, extra


class Query:
    """Retain the normalized vector which is already computed for search."""

    def __init__(self, reader):
        self.reader = reader
        self.docs = reader.docs
        self.head = reader.head
        self.blocks = []

    def retrieve(self, requests, use):
        q, ids, score = self.reader.retrieve(requests, use)
        check(use)
        self.blocks.append(q.pooled.astype("f2"))
        return q, ids, score


@dataclass
class Assets:
    nets: tuple
    models: dict
    calibration: Parameters
    maple: object
    sumac: object

    @classmethod
    def load(cls, model, reader, mode="solve"):
        # The supplied factories open only frozen generic network checkpoints.
        return cls(
            device.models(),
            dict(
                projection=gather.Map(),
                rich=gather_model.Models("field"),
                weak=rescue_model.Models("field"),
            ),
            Parameters.load(),
            model(),
            reader(mode),
        )


@dataclass
class Prepared:
    reader: Reader
    state: object
    linear: object
    contextual: Memory

    @property
    def ids(self):
        return self.state.search.ids


@dataclass
class Record:
    index: object
    secondary: np.ndarray
    hidden: Tokens

    @classmethod
    def open(cls, folder, nets):
        active, t = queue_live.reopen(folder, nets, "field")
        d = active.docs
        x = Tokens(np.load(folder / STATE), d.token, d.ptr, np.load(folder / POOLED))
        x.verify()
        return cls(active, t, x)

    def prepare(self, asks, assets):
        tap = Query(self.index)
        state = fir_device.run(tap, self.secondary, asks, assets.models["projection"], "parallel")
        a, b, _, _, _ = state.predict("adaptive", assets.models)
        forecast = Reader(Mixed(a, b, 0.75, 1.0), assets.calibration.law)
        linear = memory(state, self.index.docs, self.secondary)
        q = Tokens(
            state.search.code, state.words.question, state.words.qp, np.concatenate(tap.blocks)
        )
        q.verify()
        return Prepared(forecast, state, linear, Memory(q, self.hidden))


def create(folder, nets, docs):
    start = queue_live.now()
    size, extra = write(folder, nets, docs)
    built = queue_live.now()
    record = Record.open(folder, nets)
    check(list(record.index.pages) == docs and len(record.hidden.ptr) == len(docs) + 1)
    end = queue_live.now()
    return record, dict(
        docs=len(docs),
        tokens=len(record.hidden.token),
        index_bytes=size,
        context_bytes=extra,
        build=built - start,
        reopen=end - built,
        setup=end - start,
    )
