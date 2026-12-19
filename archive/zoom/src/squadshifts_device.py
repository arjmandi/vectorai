"""Compute both document codes in one encoder pass and expose individual full observations."""

import json
from time import perf_counter as clock

import mlx.core as mx
import numpy as np

from . import aperture
from .beacon import full_fees, observation, require
from .data import OUT
from .gather import Map, pack
from .index import pack as pool
from .lens import Reader, answer, complete
from .library import serialize
from .net import Net
from .paid_spans import visible

FILES = ("index.vzm", "tokens.npz", "terms.npy")


class Pair:
    """The main code follows the existing precision. Keep compact secondary rows while encoding."""

    def __init__(self, head):
        self.base = head
        self.chunks = []
        self.map = Map()

    def document(self, mid):
        u = self.base.document(mid)
        mx.eval(u, mid)
        n, m, _ = mid.shape
        z = self.map.forward(np.array(mid).reshape(n * m, 384))
        self.chunks.append(pack(z).reshape(n, m, 64))
        return u

    def terms(self, bank):
        lengths = bank.length
        order = np.argsort(lengths, kind="stable")
        code = np.zeros((len(bank.token), 64), np.int8)
        offset = 0
        for t in self.chunks:
            for i, j in enumerate(order[offset : offset + len(t)]):
                code[bank.ptr[j] : bank.ptr[j + 1]] = t[i, 1 : lengths[j] + 1]
            offset += len(t)
        require(offset == len(lengths) and (code != 0).any(1).all(), "Missing token projection")
        self.chunks.clear()
        return code


def write_index(folder, encoder, head, docs):
    folder.mkdir(exist_ok=False, parents=True)
    obj = Pair(head)
    bank = aperture.encode(encoder, obj, docs, "doc", batch=24)
    serialize(docs, None, folder / FILES[0], codes=pool(bank.pooled))
    aperture.save(bank, folder / FILES[1], 8)
    np.save(folder / FILES[2], obj.terms(bank))
    return sum((folder / f).stat().st_size for f in FILES)


def models(dtype=None):
    if dtype is None:
        dtype = mx.float16
    return Net("bge", dtype), Net("reader", dtype), aperture.Head("main", dtype)


def load(folder, nets):
    return Reader(folder, *nets, json.loads((OUT / "pointer_main.json").read_bytes()))


def retrieve(reader, strings):
    q, ids, score = reader.retrieve(strings, True)
    pointers, _ = aperture.predict(reader.head, q, reader.docs, ids)
    y = observation(visible(q, reader.docs, ids, score, pointers))
    return q, ids, y


def read(net, docs, pages, question, docid, ranks, batch=32):
    require(len(question) == len(docid) == len(ranks) > 0, "Inconsistent work")
    work = [complete(q, docs.ids(d), d, k) for q, d, k in zip(question, docid, ranks, strict=True)]
    paid = answer(net, work, batch)
    require(np.isfinite(paid).all() and np.array_equal(paid[:, 0], ranks), "Different full reply")
    raw = np.empty((len(work), 7), np.float64)
    raw[:, 2:5] = paid[:, 3:]
    raw[:, 5] = paid[:, 2] - paid[:, 1]
    raw[:, 6] = [len(row[0]) for row in work]
    require(np.all(paid[:, 1:3] == np.floor(paid[:, 1:3])), "Fractional span")
    offset = paid[:, 1:3].astype(int)
    for i, d in enumerate(docid):
        a, b = docs.coordinates(d, *offset[i])
        page = pages[d]
        while a < b and page[a].isspace():
            a += 1
        while a < b and page[b - 1].isspace():
            b -= 1
        require(0 <= a < b <= len(page), "Empty full quotation")
        raw[i, :2] = a, b
    return raw


def capture(reader, requests, name, block=128):
    """Archive each candidate reply once. The price evaluation uses a separate causal gate."""
    requests = list(requests)
    results, paid = [], []
    t = clock()
    search = model = 0.0
    for start in range(0, len(requests), block):
        begin = clock()
        q, ids, y = retrieve(reader, requests[start : start + block])
        words = np.array(q.code)
        results.append((q.token, q.ref, words, ids, y))
        i, j = np.indices(ids.shape).reshape(2, -1)
        mid = clock()
        row = read(reader.model, reader.docs, reader.pages, [q.ids(r) for r in i], ids.ravel(), j)
        raw = row.reshape(*ids.shape, 7)
        require(np.array_equal(raw[:, :, 6], full_fees(y)), "Different token counts")
        paid.append(raw)
        search += mid - begin
        model += clock() - mid
        if start % (8 * block) == 0 or start + block >= len(requests):
            print(name, start + len(ids), round(clock() - t, 3), flush=True)
    mx.synchronize()
    token, ref, code, ids, fields = zip(*results, strict=True)
    public = dict(
        token=np.concatenate(token),
        ref=np.concatenate(ref),
        code=np.concatenate(code),
        ids=np.concatenate(ids),
        **{k: np.concatenate([item[k] for item in fields]) for k in fields[0]},
    )
    receipts = np.concatenate(paid)
    cost = dict(
        ranking=search,
        full=model,
        requests=len(requests),
        pairs=len(requests) * 8,
        tokens=int(receipts[:, :, 6].sum()),
        query_tokens=len(public["token"]),
        max_query=int(public["question"].max()),
        peak=int(mx.get_peak_memory()),
        elapsed=clock() - t,
    )
    return public, receipts, cost
