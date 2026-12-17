"""Run a frozen book encoder without materializing a book-sized token tensor."""

from time import perf_counter as clock

import numpy as np

from .fable_encoder import Call, call_cost, pack, runs, unit
from .guten import check


def encode(engine, texts, request=False, group=512):
    start = clock()
    prefix = engine.prefix if request else []
    totals = dict(pieces=0, chunks=0, peak=0, padded=0, calls=0)
    values = []
    check(len(texts) > 0 and group > 0)
    for lo in range(0, len(texts), group):
        ids = engine.ids(texts[lo : lo + group])
        events = []
        for i, seq in enumerate(ids):
            for chunk in runs(seq, 510 - len(prefix)):
                events.append(Call(i, [*prefix, *chunk], []))
        stats = call_cost(events)
        encoded = None
        for keep, x, types in pack(events):
            stats["calls"] += 1
            stats["padded"] += x.size
            vec = unit(engine(x, types)[:, 0])
            if encoded is None:
                encoded = np.empty((len(events), vec.shape[1]), "f")
            encoded[keep] = vec
        for k, v in stats.items():
            totals[k] = max(totals[k], v) if k == "peak" else totals[k] + v
        formed = np.zeros((len(ids), encoded.shape[1]), "d")
        for event, row in zip(events, encoded, strict=True):
            formed[event.index] += (len(event.left) - len(prefix)) * row
        values.append(unit(formed).astype("f2"))
    result = np.vstack(values)
    check(len(result) == len(texts) and np.isfinite(result).all())
    return result, dict(count=len(result), bytes=result.nbytes, **totals, seconds=clock() - start)


def similarities(z):
    p, q, d = (unit(z[k]) for k in ("passage", "question", "child"))
    return q @ p.T, q @ d.T
