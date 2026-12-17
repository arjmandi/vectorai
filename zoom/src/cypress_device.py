"""Use the original numerical grouping for projections inside an overlapping CPU/GPU queue."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import aperture, fir_device, gather, queue_live
from .beacon import observation, require
from .cypress import MODES, Buffer
from .fir import Work
from .fir_device import BLOCK, Prepared, locate, rank
from .nearby import Streams
from .paid_spans import visible


def run(reader, secondary, asks, projection, mode):
    require(mode in MODES and len(asks) > 0, "Invalid preparation schedule")
    if mode in ("serial", "parallel"):
        return fir_device.run(reader, secondary, asks, projection, mode)
    d = reader.docs
    two = mode.startswith("two")
    blocks = []
    ready = deque()
    pending = deque()
    queries = []
    with (
        ThreadPoolExecutor(1) as rankings,
        ThreadPoolExecutor(1) as maps,
        ThreadPoolExecutor(int(mode[-1])) as workers,
    ):
        data = Buffer(projection, maps)

        def release():
            while ready and data.available() >= len(ready[0][0].code):
                q, ids, y = ready.popleft()
                t, g = data.take(len(q.code))
                bank = gather.Tokens(t, g, q.ptr, secondary, d.ptr)
                work = Work.issue(workers, bank, y, ids, checked=False)
                blocks.append(
                    ([q.ids(i) for i in range(len(ids))], ids, y, q.code, q.ref, t, g, work)
                )

        def search():
            q, job = pending.popleft()
            ids, prior = job.result()
            pointers = locate(reader.head, q, d, ids)
            y = observation(visible(q, d, ids, prior, pointers))
            ready.append((q, ids, y))
            release()

        for lo in range(0, len(asks), BLOCK):
            qtext = asks[lo : lo + BLOCK]
            q = aperture.encode(reader.encoder, reader.head, qtext, "query")
            pending.append((q, rankings.submit(rank, reader, qtext, q.pooled)))
            if two:
                queries.append(q.code)
            else:
                data.offer(q.code)
                if len(pending) > 1:
                    search()
        if two:
            # One complete pass after the encoding stage and before the locator.
            data.offer(np.concatenate(queries))
        data.finish()
        if two:
            for job, _, _ in data.pending:
                job.result()
        while pending:
            search()
        release()
        data.complete()
        require(not ready and len(blocks) == (len(asks) + BLOCK - 1) // BLOCK, "Missing jobs")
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
        bank = gather.Tokens(np.concatenate(t), np.concatenate(g), ptr, secondary, d.ptr)
        bank.checked(y, ids)
        vec = np.concatenate([job.receive() for job in jobs], axis=0)
    words = Streams(np.concatenate(state.text), bank.qp, d.token, d.ptr, state.ids)
    words.verify(y, d.spans)
    bag = words.features(y, "bag")
    return Prepared(state, words, bank, vec, bag)
