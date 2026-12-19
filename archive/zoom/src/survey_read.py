"""Independent candidate service. A neural input's width depends on that pair alone."""

from time import perf_counter as clock

import numpy as np

from . import aperture
from .address_kernel import kernel
from .focus_run import quotations
from .lens import complete
from .paid_spans import visible


def fixed_batches(lengths, batch=32, quantum=32, flex=False):
    a = np.asarray(lengths)
    if (
        a.ndim != 1
        or not a.size
        or a.dtype.kind not in "iu"
        or a.min() < 1
        or a.max() > 384
        or batch <= 0
        or quantum <= 0
        or 384 % quantum
    ):
        raise ValueError("Check work shapes")
    if flex:
        order = np.argsort(a, kind="stable")
        for b in range(0, len(order), batch):
            sel = order[b : b + batch]
            yield sel, int((a[sel[-1]] + 7) // 8 * 8), len(sel)
        return
    stop = (a + quantum - 1) // quantum * quantum
    for width in np.unique(stop):
        chunk = np.flatnonzero(stop == width)
        for b in range(0, len(chunk), batch):
            yield chunk[b : b + batch], int(width), batch


def answer(net, work, meter, flex=False, batch=32):
    lengths = np.array([len(z[0]) for z in work])
    out = np.empty((len(work), 6), "f")
    meter["visits"] += len(work)
    meter["tokens"] += int(lengths.sum())
    for sel, columns, slots in fixed_batches(lengths, batch, flex=flex):
        start = clock()
        ids = np.zeros((slots, columns), "i")
        types = np.zeros_like(ids)
        query = []
        for k, r in enumerate(sel):
            ids[k, : lengths[r]], types[k, : lengths[r]] = work[r][:2]
            query.extend((k, *part) for part in work[r][2])
        if slots > len(sel):
            ids[len(sel) :] = ids[len(sel) - 1]
            types[len(sel) :] = types[len(sel) - 1]
        stamp = clock()
        y = net.predict(ids, types)
        infer = clock()
        out[sel] = kernel().decode(
            np.ascontiguousarray(y[: len(sel)]), np.array(query, dtype="i"), 30
        )
        end = clock()
        meter["slots"] += slots
        meter["padded"] += slots * columns
        meter["batches"] += 1
        meter["packing"] += stamp - start
        meter["reader"] += infer - stamp
        meter["decode"] += end - infer
    return out


def prepare(net, text, head=True):
    ids = []
    handle = []
    qids = []
    begin = clock()
    rank = 0.0
    pointer = 0.0
    for j in range(0, len(text), 128):
        start = clock()
        q, where, p = net.retrieve(text[j : j + 128], head)
        loaded = clock()
        ids.append(where)
        qids.extend(q.ids(k) for k in range(len(where)))
        if head:
            x, _ = aperture.predict(net.head, q, net.docs, where, full=False)
            handle.append(visible(q, net.docs, where, p, x))
        else:
            handle.append(dict(prior=p))
        rank += loaded - start
        pointer += clock() - loaded
    a = {k: np.concatenate([v[k] for v in handle]) for k in handle[0]}
    a["ids"] = np.vstack(ids)
    assert a["ids"].shape == (len(text), 8)
    return a, qids, dict(retrieve=rank, marker=pointer, prepare=clock() - begin)


def meter():
    return dict(
        packing=0.0, reader=0.0, decode=0.0, tokens=0, visits=0, padded=0, batches=0, slots=0
    )


class Verifier:
    def __init__(self, net, qids, where, flex=False, batch=32):
        self.model = net.model
        self.docs = net.docs
        self.qids = qids
        self.where = where
        self.flex = flex
        self.batch = batch
        self.meter = meter()
        self.pair_cost = np.zeros_like(where, "i")

    def __call__(self, i, j):
        if self.pair_cost[i, j].any():
            raise ValueError("Repeated read")
        y = np.empty((len(i), 5), "f")
        for start in range(0, len(i), 8192):
            h = slice(start, start + 8192)
            tic = clock()
            ids = self.where[i[h], j[h]]
            work = [
                complete(self.qids[q], self.docs.ids(idx), idx, z)
                for q, z, idx in zip(i[h], j[h], ids, strict=True)
            ]
            self.pair_cost[i[h], j[h]] = [len(x[0]) for x in work]
            self.meter["packing"] += clock() - tic
            raw = answer(self.model, work, self.meter, self.flex, self.batch)
            tic = clock()
            y[h] = quotations(self.docs, ids, raw, j[h])
            self.meter["decode"] += clock() - tic
        return y
