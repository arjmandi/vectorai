"""Independent requests on a common document, including the suffix-first reader."""

import random
from dataclasses import asdict
from time import perf_counter

import mlx.core as mx
import numpy as np

from .bary_audit import audit
from .bary_writer import Author
from .folio_build import timed
from .folio_handles import commit, trial
from .match_local import observe
from .match_menu import chart
from .match_order import Layout, read
from .match_pack import Ragged
from .match_run import drift
from .spine_calls import invoke

FRONT = Layout(True, False)
BACK = Layout(False, False)


def one(net, frame, native, name, tail):
    if not isinstance(frame.banks[0], Ragged):
        return invoke(net, frame, native, name, tail)
    if frame.route is not None or frame.updates is not None:
        raise ValueError("This reader expects ordinary full-depth grouped attention")
    z = read(net, frame.banks, tail, BACK if name == "back" else FRONT)
    mx.eval(z)
    return np.array(z).astype(float)


def reply(net, frames, native, tails, seed, show=True, implementation=one):
    rng = random.Random(seed)
    calls = []
    if not frames or not tails:
        raise ValueError("Missing request or method")
    for row, tail in enumerate(tails):
        order = list(frames)
        rng.shuffle(order)
        for slot, name in enumerate(order):
            output, seconds = timed(implementation, net, frames[name], native, name, tail)
            if isinstance(output, tuple):
                z, extra = output
            else:
                z, extra = output, {}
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
                    **extra,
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


def prepare(net, book, menu, count, opts, writer=Author):
    worker = writer(net, book, menu, count, **opts)
    frames, native, info, clock = worker.construct()
    if list(frames) != chart(menu):
        raise ValueError("Unplanned execution order")
    meta = dict(
        prefix=commit(book.prefix),
        repeat=commit(book.repeat),
        probes=count,
        config=[dict(kind=type(t).__name__, plan=asdict(t)) for t in menu],
        options=opts,
        methods=info,
        charges=clock,
    )
    return frames, native, meta


def run(net, pair, count, menu, seed, *, short=False, show=True, **kw):
    if pair.split != "train" or pair.article not in range(4):
        raise ValueError("Development pilot uses the first four training stories only")
    t0 = perf_counter()
    mx.clear_cache()
    mx.reset_peak_memory()
    book = trial(pair, 384) if short else pair.open()
    if show:
        print("writing", pair.article, len(book.prefix), len(menu) + 4, flush=True)
    (frames, native, meta), setup = timed(prepare, net, book, menu, count, kw)
    identity = commit(meta)
    peak_write = mx.get_peak_memory()
    if show:
        print(
            "ready",
            pair.article,
            identity,
            round(setup, 3),
            round(peak_write * 1e-9, 3),
            flush=True,
        )
    req = pair.requests()
    if req["free"] != book.prefix[:8]:
        raise ArithmeticError("Mismatched header")
    tails = [t[:48] for t in req["tails"][:2]] if short else req["tails"]
    calls, serve = timed(reply, net, frames, native, tails, seed, show)
    peak = mx.get_peak_memory()
    delta, changes = drift(calls, "full", "native")
    if delta > 0.5:
        raise ArithmeticError("Native reference discrepancies")
    if show:
        print("answered", pair.article, len(tails), round(serve, 3), delta, changes, flush=True)
    trace, diag = timed(observe, net, frames, tails[0])
    bounds, inspection = timed(audit, frames, pair.article)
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
        audit=bounds,
        setup=setup,
        serve=serve,
        diagnostic=diag,
        inspection=inspection,
        peak_write=peak_write,
        peak_read=peak,
        peak_total=mx.get_peak_memory(),
        max_drift=delta,
        disagreements=changes,
        seconds=perf_counter() - t0,
    )
