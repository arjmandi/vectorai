"""Fork a trimmed prefix. Only the two suffixes are independent computation."""

from contextlib import contextmanager
from functools import wraps
from unittest.mock import patch

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

from .folio_mask import causal
from .triangle import exposed


def trim(cache, count):
    if count < 0 or not cache:
        raise ValueError("Invalid cache")
    size = cache[0].offset
    if not all(c.offset == size for c in cache) or size < count:
        raise ValueError("Insufficient cache")
    if size > count and trim_prompt_cache(cache, size - count) != size - count:
        raise ArithmeticError("Incorrect trim")
    if any(c.offset != count for c in cache):
        raise ArithmeticError("Wrong length")


def branch(net, cache):
    out = make_prompt_cache(net)
    for a, b in zip(out, cache, strict=True):
        if b.offset < 1 or type(a) is not type(b):
            raise ValueError("Expected complete history")
        a.state = b.state
        if a.offset != b.offset or a.keys.shape[2] != a.offset or a.values.shape[2] != a.offset:
            raise ArithmeticError("The next append must allocate new storage")
    mx.eval([c.state for c in out])
    return out


@contextmanager
def rule(net, correct):
    """Observe exactly which model calls would expose rows. Patch this process for one answer."""
    prev = type(net).__call__
    observations = []
    d = net.args.head_dim

    @wraps(prev)
    def step(model, inputs, mask=None, cache=None):
        if (
            model is not net
            or cache is None
            or mask is not None
            or inputs.ndim != 2
            or inputs.shape[0] != 1
        ):
            raise ValueError("Unexpected call")
        n, t = cache[0].offset, inputs.shape[1]
        rows = exposed(n, t, d)
        observations.append((n, t, rows))
        if correct and rows:
            mask = causal(n, t)
        return prev(model, inputs, mask=mask, cache=cache)

    with patch.object(type(net), "__call__", step):
        yield observations


def confirm(observations, event):
    positions = event.kept
    total = 0
    for n, t, r in observations:
        if n != positions or t < 1:
            raise ArithmeticError("Nonconsecutive positions")
        if n >= event.length and t != 1:
            raise ArithmeticError("Unexpected decoding length")
        positions += t
        total += r
    if positions < event.length or total != event.local:
        raise ArithmeticError("The recorded call differs from the intended shape")
