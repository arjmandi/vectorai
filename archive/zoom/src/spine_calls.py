"""Time the competing single-letter readers with the same requests and synchronizations."""

import random
from dataclasses import asdict
from time import perf_counter

import mlx.core as mx
import numpy as np

from .folio_build import timed
from .folio_call import native_read
from .folio_handles import commit, trial
from .folio_mask import causal
from .folio_reader import letter_logits, read, tokens
from .spine_read import Exit
from .spine_read import read as partial
from .spine_writer import construct


def invoke(net, frame, native, name, tail):
    if name == "native":
        logits = native_read(net, native, tail)
    elif frame.route is None and frame.updates is None:
        logits = read(net, frame.banks, tail)
    else:
        route = frame.route or Exit(len(frame.banks), "early")
        logits = partial(net, frame.banks, tail, route, frame.path, frame.updates)
    mx.eval(logits)
    return np.array(logits).astype(float)


def answer(net, frames, native, tails, seed, show=False):
    if not tails or not frames:
        raise ValueError("No requests or readers")
    rng = random.Random(seed)
    records = []
    for i, tail in enumerate(tails):
        order = list(frames)
        rng.shuffle(order)
        for slot, name in enumerate(order):
            x, elapsed = timed(invoke, net, frames[name], native, name, tail)
            if x.shape != (4,) or not np.isfinite(x).all():
                raise ArithmeticError("Invalid choice logits")
            records.append(
                dict(
                    row=i,
                    pass_id=0,
                    slot=slot,
                    name=name,
                    n=len(tail),
                    seconds=elapsed,
                    logits=x.tolist(),
                )
            )
        if show and (i == 0 or i + 1 == len(tails) or (i + 1) % 5 == 0):
            print(
                "request",
                i + 1,
                len(tails),
                round(sum(t["seconds"] for t in records), 3),
                flush=True,
            )
    return records


def uncached(net, ids, chunk=512):
    from mlx_lm.models.cache import make_prompt_cache

    if not ids or chunk < 1:
        raise ValueError("Empty uncached case")
    cache = make_prompt_cache(net)
    for i in range(0, len(ids), chunk):
        part = ids[i : i + chunk]
        h = net.model(tokens(part), mask=causal(i, len(part)), cache=cache)
        if i + chunk < len(ids):
            mx.eval([c.state for c in cache])
    z = letter_logits(net, h)
    mx.eval(z)
    return np.array(z).astype(float)


def cold_trial(net, doc, tail, chunk, records):
    x, seconds = timed(uncached, net, doc.prefix + tail, chunk)
    r = next(c for c in records if c["row"] == 0 and c["name"] == "native")
    return dict(
        cold=seconds,
        cold_drift=float(np.max(np.abs(x - r["logits"]))),
        cold_same=int(x.argmax() == np.argmax(r["logits"])),
        cold_base=r["seconds"],
    )


def writer(net, book, count, menu, kw):
    frames, cache, info, clock = construct(net, book, count, menu, **kw)
    config = [dict(kind=type(t).__name__, plan=asdict(t)) for t in menu]
    meta = dict(
        prefix=commit(book.prefix),
        repeat=commit(book.repeat),
        probes=count,
        config=config,
        options=kw,
        methods=info,
        charges=clock,
    )
    return frames, cache, meta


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
    """The request-opening handle is not accessible to writer()."""
    t0 = perf_counter()
    mx.clear_cache()
    mx.reset_peak_memory()
    doc = trial(pair, warm) if short else pair.open()
    if show:
        print("writing", pair.article, len(doc.prefix), len(menu) + 4, flush=True)
    (frames, native, meta), setup = timed(writer, net, doc, count, menu, kw)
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
    if req["free"] != doc.prefix[:8]:
        raise ArithmeticError("Wrong question header")
    tails = [tail[:48] for tail in req["tails"][:2]] if short else req["tails"]
    calls, serve = timed(answer, net, frames, native, tails, seed, show)
    read_peak = mx.get_peak_memory()
    z = {
        r["name"]: np.array([t["logits"] for t in calls if t["name"] == r["name"]])
        for r in calls[: len(frames)]
    }
    drift = float(np.max(np.abs(z["full"] - z["native"])))
    changed = int((z["full"].argmax(1) != z["native"].argmax(1)).sum())
    if drift > 0.5:
        raise ArithmeticError("Full and native cache disagree")
    if show:
        print("answered", pair.article, len(tails), round(serve, 3), drift, changed, flush=True)
    if observe is not None:
        trace, diagnostic = timed(observe, net, frames, tails[0])
    else:
        trace, diagnostic = [], 0.0
    del frames, native
    extra = cold_trial(net, doc, tails[0], kw.get("chunk", 512), calls) if cold else {}
    return dict(
        article=pair.article,
        split=pair.split,
        seed=seed,
        short=short,
        writer=meta,
        commit=identity,
        n=len(tails),
        prefix=len(doc.prefix),
        repeat=len(doc.repeat),
        ask=sum(map(len, tails)),
        suffix=commit(tails),
        calls=calls,
        trace=trace,
        setup=setup,
        serve=serve,
        diagnostic=diagnostic,
        peak_write=write_peak,
        peak_read=read_peak,
        peak_total=mx.get_peak_memory(),
        max_drift=drift,
        disagreements=changed,
        seconds=perf_counter() - t0,
        **extra,
    )
