"""Answer fresh requests in a reproducibly shuffled order. The caller cannot see labels."""

import random

import mlx.core as mx
import numpy as np

from .folio_build import timed
from .folio_mask import causal
from .folio_reader import letter_logits, read, tokens


def native_read(net, cache, tail):
    from mlx_lm.models.cache import trim_prompt_cache

    start = cache[0].offset
    h = net.model(tokens(tail), mask=causal(start, len(tail)), cache=cache)
    z = letter_logits(net, h)
    if trim_prompt_cache(cache, len(tail)) != len(tail) or any(c.offset != start for c in cache):
        raise ArithmeticError("Native cache did not reset")
    return z


def invoke(net, memory, native, name, tail):
    if name == "native":
        logits = native_read(net, native, tail)
    else:
        logits = read(net, memory[name], tail)
    mx.eval(logits)
    return np.array(logits).astype(float)


def answer(net, memory, native, tails, seed, rounds=1):
    if not tails or not memory or rounds < 1:
        raise ValueError("Missing requests")
    rng = random.Random(seed)
    records = []
    for i, tail in enumerate(tails):
        for r in range(rounds):
            order = list(memory)
            rng.shuffle(order)
            for slot, name in enumerate(order):
                x, elapsed = timed(invoke, net, memory, native, name, tail)
                if x.shape != (4,) or not np.isfinite(x).all():
                    raise ArithmeticError("Missing or invalid choice")
                records.append(
                    dict(
                        row=i,
                        pass_id=r,
                        slot=slot,
                        name=name,
                        n=len(tail),
                        seconds=elapsed,
                        logits=x.tolist(),
                    )
                )
    return records
