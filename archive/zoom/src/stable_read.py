"""Replay a prescribed prefill schedule without changing the model or the sampler."""

from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from time import perf_counter
from unittest.mock import patch

import mlx.core as mx
import numpy as np
from mlx_lm import stream_generate
from mlx_lm.generate import generation_stream
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.sample_utils import make_sampler

from .folio_mask import causal
from .stable import Price, fixed, free, optimal
from .triangle import exposed
from .triangle_branch import branch, trim

METHODS = ("existing", "uniform", "planned", "flexible")
CAP = 512


@dataclass(frozen=True)
class Request:
    keep: int
    ends: tuple
    rule: str

    def __post_init__(self):
        if (
            self.keep < 0
            or not self.ends
            or self.rule not in ("auto", "safe", "explicit", "historical")
            or any(
                not 0 < x - y <= CAP
                for y, x in zip((self.keep, *self.ends[:-1]), self.ends, strict=True)
            )
        ):
            raise ValueError("Invalid request")
        if self.rule == "safe" and (self.keep % 16 or any(x % 16 for x in self.ends[:-1])):
            raise ValueError("Off-grid block")

    @property
    def length(self):
        return self.ends[-1]

    @property
    def tokens(self):
        return self.length - self.keep


def plan(seqs, name, cold):
    if name not in METHODS:
        raise ValueError("Unknown scheduling method")
    price = Price(CAP, 1 if name == "flexible" else 16, 64)
    if name == "existing":
        reuse = (0,) * len(seqs) if cold else free(seqs, price).retained
        return tuple(
            Request(k, (*range(k + CAP, len(p), CAP), len(p)), "auto")
            for p, k in zip(seqs, reuse, strict=True)
        )
    made = fixed(seqs, price) if name == "uniform" else optimal(seqs, price)
    rule = "explicit" if name == "flexible" else "safe"
    reuse = (0,) * len(seqs) if cold else made.retained
    return tuple(
        Request(k, tuple(d for d in path if d > k), rule)
        for k, path in zip(reuse, made.paths, strict=True)
    )


def mask(rule, start, n):
    if rule not in ("auto", "safe", "explicit", "historical"):
        raise ValueError("Choose a visibility rule")
    if n == 1 or not start:
        return None
    risk = exposed(start, n)
    if risk and rule == "safe":
        raise ArithmeticError("Unsafe visibility")
    return causal(start, n) if rule == "explicit" or (rule == "auto" and risk) else None


@contextmanager
def observe(net, request):
    """Preserve native 512-token chunking when requested. Otherwise split at planned cuts."""
    previous = type(net).__call__
    marked = []
    scores = []
    n = request.length

    @wraps(previous)
    def step(model, inputs, mask=None, cache=None):
        if (
            model is not net
            or mask is not None
            or cache is None
            or inputs.ndim != 2
            or len(inputs) != 1
        ):
            raise ValueError("Unplanned inference arguments")
        offset = cache[0].offset
        finish = offset + inputs.shape[1]
        if offset >= n:
            if inputs.shape[1] != 1:
                raise ValueError("Unexpected generation block")
            return previous(model, inputs, cache=cache)
        if (
            finish > n
            or finish not in request.ends
            or offset != (marked[-1] if marked else request.keep)
        ):
            raise ValueError("The scheduled input is incomplete")
        start = offset
        for end in request.ends:
            if end <= offset or end > finish:
                continue
            allowed = visibility(request.rule, start, end - start)
            result = previous(
                model, inputs[:, start - offset : end - offset], mask=allowed, cache=cache
            )
            marked.append(end)
            if end == n:
                scores.append(result[0, -1])
            if end < finish:
                mx.eval([c.state for c in cache])
                mx.clear_cache()
            start = end
        return result

    visibility = mask
    with patch.object(type(net), "__call__", step):
        yield scores
    if tuple(marked) != request.ends or len(scores) != 1:
        raise ArithmeticError("Wrong block boundaries or prompt outputs")


def bits(x):
    if x.dtype not in (mx.float32, mx.float16, mx.bfloat16):
        raise ValueError("Expected floating point")
    return np.array(x.view(mx.uint16 if x.itemsize == 2 else mx.uint32), copy=True, order="C")


def states(cache, n):
    if not cache or any(c.offset < n for c in cache):
        raise ArithmeticError("Missing state")
    return tuple(tuple(bits(t[:, :, :n]) for t in c.state) for c in cache)


def counts(left, right):
    if left.dtype != right.dtype or left.shape != right.shape:
        raise ValueError("Mismatched state arrays")
    return int(np.count_nonzero(left != right))


def layers(x, y):
    return [(counts(k, u), counts(v, w)) for (k, v), (u, w) in zip(x, y, strict=True)]


@dataclass
class Reply:
    ids: tuple
    text: str
    prompt: np.ndarray
    kv: tuple
    stats: dict
    scores: tuple


def compare(x, y):
    diff = layers(x.kv, y.kv)
    key = sum(t[0] for t in diff)
    val = sum(t[1] for t in diff)
    z = counts(x.prompt, y.prompt)
    return dict(
        key=key,
        value=val,
        changed_layers=sum(bool(a + b) for a, b in diff),
        logits=z,
        changed=int(x.ids != y.ids),
        words=int(x.text != y.text),
        discrepancy=int(bool(key + val + z) or x.ids != y.ids or x.text != y.text),
    )


def serve(
    net, tok, cache, full, r, *, copy=False, generate=True, detail=False, capture=True, limit=80
):
    if len(full) != r.length or limit < 1 or (r.keep and cache is None):
        raise ValueError("Missing prompt or retained state")
    mx.synchronize()
    start = perf_counter()
    if r.keep:
        trim(cache, r.keep)
        if copy:
            cache = branch(net, cache)
    else:
        cache = make_prompt_cache(net)
    ids = []
    pieces = []
    profiles = []
    prompt = list(full[r.keep :])
    # All boundaries after keep are counted, regardless of split mechanism.
    # Let the outer generator split only when all its cuts are in the schedule.
    # Otherwise observe() dispatches the entire prompt at the requested boundaries.
    native = (*range(r.keep + CAP, r.length, CAP), r.length)
    block = CAP if r.rule in ("historical", "auto") and r.ends == native else r.tokens
    first = None
    with observe(net, r) as output:
        if generate:
            for z in stream_generate(
                net,
                tok,
                prompt=prompt,
                max_tokens=limit,
                sampler=make_sampler(temp=0.0),
                prompt_cache=cache,
                prefill_step_size=block,
            ):
                if first is None:
                    first = perf_counter() - start
                pieces.append(z.text)
                if z.generation_tokens == len(ids) + 1:
                    ids.append(int(z.token))
                    if detail:
                        profiles.append(z.logprobs)
                elif (
                    z.finish_reason != "length"
                    or z.generation_tokens != len(ids)
                    or ids[-1] != z.token
                ):
                    raise ArithmeticError("Ambiguous stop position")
        else:
            with mx.stream(generation_stream):
                prev = r.keep
                for d in r.ends:
                    z = net(mx.array(full[prev:d])[None], cache=cache)
                    if d < r.length:
                        mx.eval([c.state for c in cache])
                        mx.clear_cache()
                    else:
                        mx.eval(z[:, -1])
                    prev = d
    mx.synchronize()
    elapsed = perf_counter() - start
    if generate and (not ids or first is None or len(ids) > limit or first > elapsed):
        raise ArithmeticError("Missing answer or timing")
    kv = states(cache, len(full)) if capture else ()
    logit = bits(output[0])
    stats = dict(
        tokens=r.tokens,
        blocks=len(r.ends),
        positions=r.length,
        generated=len(ids),
        first=first,
        seconds=elapsed,
    )
    return cache, Reply(
        tuple(ids),
        "".join(pieces).strip(),
        logit,
        kv,
        stats,
        tuple(np.asarray(z.astype(mx.float32)) for z in profiles),
    )


def first_change(x, y):
    """Two top-log-probability gaps at the first discordant choice after a common history."""

    def gap(z):
        if z.ndim != 1 or len(z) < 2 or not np.isfinite(z).all():
            raise ValueError("Check log probabilities")
        high = np.partition(z, -2)[-2:]
        return float(high.max() - high.min())

    for i, (a, b) in enumerate(zip(x.ids, y.ids, strict=False)):
        if a != b:
            u = x.scores[i]
            v = y.scores[i]
            if u[a] != u.max() or v[b] != v.max():
                raise ArithmeticError("Non-greedy output")
            return dict(
                common=i,
                first_gap=gap(u),
                second_gap=gap(v),
                preference_a=float(u[a] - u[b]),
                preference_b=float(v[b] - v[a]),
                max_log_delta=float(np.max(np.abs(u - v))),
            )
    if x.ids != y.ids:
        raise ArithmeticError("Different token counts with no differing decision")
    return dict(
        common=len(x.ids),
        first_gap=None,
        second_gap=None,
        preference_a=None,
        preference_b=None,
        max_log_delta=None,
    )
