"""Overlap independent blocks of the same search while the device works through the queue."""

from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from . import aperture, gather, queue_live
from . import squadshifts_device as device
from .address_kernel import kernel
from .beacon import observation, require
from .dividend import Context
from .fir import MODES, WRITERS, Work
from .index import features, pack, sorted_prior, terms
from .library import serialize
from .nearby import Streams, design
from .paid_spans import visible
from .queue_budget import SCHEDULES

BLOCK = queue_live.BLOCK


class Writer(device.Pair):
    def __init__(self, head, worker):
        super().__init__(head)
        self.worker = worker

    def project(self, x):
        n, m, d = x.shape
        z = self.map.forward(x.reshape(n * m, d))
        return gather.pack(z).reshape(n, m, 64)

    def document(self, mid):
        u = self.base.document(mid)
        mx.eval(u, mid)
        self.chunks.append(self.worker.submit(self.project, np.array(mid)))
        return u

    def terms(self, bank):
        self.chunks = [f.result() for f in self.chunks]
        return super().terms(bank)


def create(folder, nets, docs, method):
    require(method in WRITERS and not folder.exists(), "New index required")
    if method == "serial":
        return queue_live.create(folder, nets, docs, "field")
    encoder, _, head = nets
    start = queue_live.now()
    folder.mkdir(exist_ok=False, parents=True)
    with ThreadPoolExecutor(1) as pool:
        obj = Writer(head, pool)
        bank = aperture.encode(encoder, obj, docs, "doc", batch=24)
        serialize(docs, None, folder / device.FILES[0], codes=pack(bank.pooled))
        aperture.save(bank, folder / device.FILES[1], 8)
        np.save(folder / device.FILES[2], obj.terms(bank))
    size = sum((folder / f).stat().st_size for f in device.FILES)
    built = queue_live.now()
    reader, secondary = queue_live.reopen(folder, nets, "field")
    end = queue_live.now()
    require(list(reader.pages) == docs and len(reader.docs.ptr) == len(docs) + 1, "Source mismatch")
    stats = dict(
        category="field",
        docs=len(docs),
        tokens=len(reader.docs.token),
        index_bytes=size,
        build=built - start,
        reopen=end - built,
        setup=end - start,
    )
    return reader, secondary, stats


def rank(reader, requests, pooled):
    lexical = reader.bm.score(requests)
    pool, x = features(
        pooled @ reader.dense.T,
        lexical,
        reader.bm.length,
        np.array([len(terms(z)) for z in requests]),
    )
    order, prior = sorted_prior(reader.rank, x)
    return np.take_along_axis(pool, order[:, :8], axis=1), prior[:, :8]


def locate(head, q, d, ids):
    """Use the exact logical shapes of aperture.predict. Decode one batch behind the GPU."""
    n, k = ids.shape
    x, query, mask = aperture.lookup(q, np.arange(n))
    state = head.query(x, mask, mx.array(q.ref))
    token = ids.ravel()
    which = np.repeat(np.arange(n), k)
    length = d.length[token]
    order = np.argsort(length, kind="stable")
    result = np.empty((n * k, 6))

    def ready(index, logs):
        result[index] = kernel().anchors(np.array(logs), length[index], 30)

    pending = None
    for i in range(0, len(order), 128):
        ix = order[i : i + 128]
        article, name, ok = aperture.lookup(d, token[ix])
        subset = mx.array(which[ix].astype("i"))
        logs = head.forward(
            [v[subset] for v in state], query[subset], mask[subset], article, name, ok
        )
        logs = logs.astype(mx.float32)
        mx.async_eval(logs)
        if pending is not None:
            ready(*pending)
        pending = ix, logs
    ready(*pending)
    return result.reshape(n, k, 6)


def launch(reader, asks, projection, worker):
    q = aperture.encode(reader.encoder, reader.head, asks, "query")
    scores = worker.submit(rank, reader, asks, q.pooled)
    code = np.array(q.code)
    projection_job = worker.submit(projection.forward, code, True)
    return q, code, scores, projection_job


def prepare(reader, secondary, workers, queued):
    q, code, scores, projection = queued
    ids, prior = scores.result()
    pointers = locate(reader.head, q, reader.docs, ids)
    y = observation(visible(q, reader.docs, ids, prior, pointers))
    t, g = projection.result()
    bank = gather.Tokens(t, g, q.ptr, secondary, reader.docs.ptr)
    work = Work.issue(workers, bank, y, ids, checked=False)
    return [q.ids(i) for i in range(len(ids))], ids, y, code, q.ref, t, g, work


def stream(reader, secondary, asks, projection, threads):
    blocks = []
    pending = deque()
    with ThreadPoolExecutor(1) as host, ThreadPoolExecutor(threads) as workers:
        for i in range(0, len(asks), BLOCK):
            pending.append(launch(reader, asks[i : i + BLOCK], projection, host))
            if len(pending) > 1:
                blocks.append(prepare(reader, secondary, workers, pending.popleft()))
        while pending:
            blocks.append(prepare(reader, secondary, workers, pending.popleft()))
        text, indices, fields, code, ref, t, g, jobs = zip(*blocks, strict=True)
        y = {k: np.concatenate([x[k] for x in fields]) for k in fields[0]}
        ids = np.concatenate(indices)
        state = queue_live.Search(
            [row for piece in text for row in piece],
            ids,
            y,
            np.concatenate(code),
            np.concatenate(ref),
        )
        ptr = np.r_[0, np.cumsum(y["question"])]
        bank = gather.Tokens(np.concatenate(t), np.concatenate(g), ptr, secondary, reader.docs.ptr)
        bank.checked(y, ids)
        vec = np.concatenate([job.receive() for job in jobs], axis=0)
    return state, bank, vec


@dataclass
class Prepared:
    search: queue_live.Search
    words: Streams
    terms: gather.Tokens
    field: np.ndarray
    bag: np.ndarray

    def predict(self, method, models):
        y = self.search.fields
        rich = models["rich"].observe(y, self.words, self.field, design(y, self.bag))
        weak = models["weak"].observe(y, self.bag, self.field) if method != "one" else None
        context = (
            Context.make(y, self.bag, self.field) if method in (*SCHEDULES, "selective") else None
        )
        return rich, weak, context, self.words, self.terms

    def arrays(self):
        s = self.search
        return dict(
            ids=s.ids,
            code=s.code,
            ref=s.ref,
            tokens=self.words.question,
            qp=self.words.qp,
            q=self.terms.q,
            g=self.terms.g,
            features=self.field,
            bag=self.bag,
            **s.fields,
        )


def run(reader, secondary, asks, projection, mode):
    require(mode in MODES and len(asks) > 0, "Missing preparation stage")
    d = reader.docs
    if mode.startswith("overlap"):
        current, bank, vec = stream(reader, secondary, asks, projection, int(mode[-1]))
    else:
        current = queue_live.locate(reader, asks, True, defaultdict(float))
        ptr = np.r_[0, np.cumsum(current.fields["question"])]
        t, g = projection.forward(current.code, True)
        bank = gather.Tokens(t, g, ptr, secondary, d.ptr)
        if mode == "serial":
            vec = bank.analyze(current.fields, current.ids, view="field")
        else:
            with ThreadPoolExecutor(4) as workers:
                vec = Work.issue(workers, bank, current.fields, current.ids).receive()
    require(len(current.ids) == len(asks), "Wrong request count")
    words = Streams(np.concatenate(current.text), bank.qp, d.token, d.ptr, current.ids)
    words.verify(current.fields, d.spans)
    bag = words.features(current.fields, "bag")
    return Prepared(current, words, bank, vec, bag)
