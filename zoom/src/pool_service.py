"""Independent book construction and live question service for each one-pass memory."""

from hashlib import sha256
from time import perf_counter as clock

import numpy as np

from .guten import check
from .guten_encoder import encode as base
from .guten_session import gather
from .pool import METHODS, encode, lift, query
from .pool_model import observations
from .sparse_service import serve

ONE = tuple(k for k in METHODS if not k.endswith("_separate"))
MODES = ("dense", *ONE)


def fingerprint(raw):
    """Include the role and shape, even if a pair of rows happens to coincide."""
    check(set(raw) == {"passage", "child"})
    h = sha256()
    for k in ("passage", "child"):
        z = raw[k]
        check(z.dtype == np.dtype("f2") and z.ndim == 2 and z.shape[1] == 384)
        h.update(k.encode())
        h.update(np.asarray(z.shape, "<i8").tobytes())
        h.update(z.astype("<f2", copy=False).tobytes())
    return h.hexdigest()


def build(mode, engine, shelf):
    check(mode in MODES)
    t = clock()
    if mode == "dense":
        passage, a = base(engine, shelf.chunks)
        child, b = base(engine, [shelf.local(i) for i in range(len(shelf.lo))])
        stats = {k: a[k] + b[k] for k in ("chunks", "pieces", "padded")}
    else:
        key, plan = mode.split("_")
        check(engine.name == key)
        if plan == "late":
            passage, child, stats = encode(engine, shelf.chunks, shelf)
        else:
            local = [shelf.local(i) for i in range(len(shelf.lo))]
            child, _, stats = encode(engine, local)
            passage = lift(shelf, child)
    raw = {"passage": passage, "child": child}
    elapsed = clock() - t
    check(
        len(passage) == len(shelf.chunks)
        and len(child) == len(shelf.lo)
        and 0 < stats["pieces"] <= stats["padded"]
        and all(np.isfinite(v).all() for v in raw.values())
    )
    return raw, dict(
        mode=mode,
        encoding=elapsed,
        **{k: stats[k] for k in ("chunks", "pieces", "padded")},
        sha=fingerprint(raw),
    )


def contextual(rule, engine, reader, models, index, questions):
    mode = models.mode
    check(mode in ONE and mode.split("_")[0] == engine.name)
    check(set(index.vectors) == {"passage", "child"})

    def locate(phase, plan, i=None, j=None):
        data = observations(plan, mode, phase)
        if i is not None:
            data = gather(data, i, j)
        return models.location(phase, data)

    return serve(
        rule,
        reader,
        models,
        index,
        questions,
        lambda x: index.initial(questions, x),
        locate,
        encoder=lambda texts: query(engine, texts),
    )
