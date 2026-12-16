"""Execute matched independent reads with a precommitted, document-only writer."""

import random
from dataclasses import asdict
from time import perf_counter

import mlx.core as mx
import numpy as np

from .folio_build import timed
from .folio_handles import commit, trial
from .match_pack import Ragged, read
from .match_writer import Writer
from .spine_calls import cold_trial, invoke


def one(net, frame, native, name, tail):
    if not isinstance(frame.banks[0], Ragged):
        return invoke(net, frame, native, name, tail)
    z = read(net, frame.banks, tail, frame.route, frame.path)
    mx.eval(z)
    return np.array(z).astype(float)


def reply(net, frames, native, tails, seed, show=False):
    rng = random.Random(seed)
    calls = []
    if not tails or not frames:
        raise ValueError("Missing request or method")
    for row, tail in enumerate(tails):
        order = list(frames)
        rng.shuffle(order)
        for slot, name in enumerate(order):
            z, seconds = timed(one, net, frames[name], native, name, tail)
            if z.shape != (4,) or not np.isfinite(z).all() or seconds <= 0:
                raise ArithmeticError("Invalid answer")
            calls.append(
                dict(
                    name=name,
                    row=row,
                    n=len(tail),
                    slot=slot,
                    pass_id=0,
                    seconds=seconds,
                    logits=z.tolist(),
                )
            )
        if show and (row == 0 or (row + 1) % 5 == 0 or row + 1 == len(tails)):
            print(
                "request",
                row + 1,
                len(tails),
                round(sum(t["seconds"] for t in calls), 3),
                flush=True,
            )
    return calls


def prepare(net, book, menu, count, kw):
    worker = Writer(net, book, menu, count, **kw)
    frames, native, info, clock = worker.construct()
    meta = dict(
        prefix=commit(book.prefix),
        repeat=commit(book.repeat),
        probes=count,
        config=[dict(kind=type(t).__name__, plan=asdict(t)) for t in menu],
        options=kw,
        methods=info,
        charges=clock,
    )
    return frames, native, meta


def drift(calls, a, b):
    x, y = [np.array([t["logits"] for t in calls if t["name"] == name]) for name in (a, b)]
    if not len(x) or x.shape != y.shape:
        raise ValueError("Incomplete paired outputs")
    return float(np.max(np.abs(x - y))), int((x.argmax(1) != y.argmax(1)).sum())


def run(
    net,
    pair,
    count,
    menu,
    seed,
    *,
    short=False,
    warm=384,
    show=True,
    observe=None,
    cold=False,
    **kw,
):
    t0 = perf_counter()
    mx.clear_cache()
    mx.reset_peak_memory()
    book = trial(pair, warm) if short else pair.open()
    if show:
        print("writing", pair.article, len(book.prefix), len(menu) + 4, flush=True)
    (frames, native, meta), setup = timed(prepare, net, book, menu, count, kw)
    identity = commit(meta)
    write_peak = mx.get_peak_memory()
    if show:
        print(
            "ready",
            pair.article,
            identity,
            round(setup, 3),
            round(write_peak * 1e-9, 3),
            flush=True,
        )
    req = pair.requests()
    if req["free"] != book.prefix[:8]:
        raise ArithmeticError("Mismatched header")
    tails = [tail[:48] for tail in req["tails"][:2]] if short else req["tails"]
    calls, serve = timed(reply, net, frames, native, tails, seed, show)
    peak = mx.get_peak_memory()
    delta, changes = drift(calls, "full", "native")
    if delta > 0.5:
        raise ArithmeticError("Native reference discrepancies")
    if show:
        print("answered", pair.article, len(tails), round(serve, 3), delta, changes, flush=True)
    trace, diag = ([], 0.0) if observe is None else timed(observe, net, frames, tails[0])
    del frames, native
    extra = cold_trial(net, book, tails[0], kw.get("chunk", 512), calls) if cold else {}
    return dict(
        article=pair.article,
        split=pair.split,
        seed=seed,
        short=short,
        writer=meta,
        commit=identity,
        n=len(tails),
        prefix=len(book.prefix),
        repeat=len(book.repeat),
        ask=sum(map(len, tails)),
        suffix=commit(tails),
        calls=calls,
        trace=trace,
        setup=setup,
        serve=serve,
        diagnostic=diag,
        peak_write=write_peak,
        peak_read=peak,
        peak_total=mx.get_peak_memory(),
        max_drift=delta,
        disagreements=changes,
        seconds=perf_counter() - t0,
        **extra,
    )
