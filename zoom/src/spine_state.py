"""Sample prefix trajectories once. The estimator commits to future states before requests."""

from dataclasses import dataclass

import mlx.core as mx

from .folio_fit import f32
from .folio_mask import causal
from .folio_reader import freeze, sample_positions, tokens


def normalize(h, eps=1.0e-6):
    if eps <= 0:
        raise ValueError("Invalid normalizer")
    x = f32(h)
    return x * mx.rsqrt((x * x).mean(-1, keepdims=True) + eps)


def record(model, ids, count, chunk=512, front=16):
    """Prefix samples taken from layer inputs, with frozen batch size one."""
    from mlx_lm.models.cache import make_prompt_cache

    n = len(ids)
    if chunk < 1:
        raise ValueError("Empty block")
    requested = sample_positions(n, count, front)
    data = [[] for _ in model.layers]
    cache = make_prompt_cache(model)
    for i in range(0, n, chunk):
        part = ids[i : i + chunk]
        local = [j - i for j in requested if i <= j < i + len(part)]
        key = mx.array(local, dtype=mx.int32) if local else None
        h = model.model.embed_tokens(tokens(part))
        mask = causal(i, len(part))
        for layer, c, buf in zip(model.layers, cache, data, strict=True):
            if c.offset != i:
                raise ValueError("Broken prefix")
            if local:
                buf.append(mx.take(h[0], key, axis=0))
            h = layer(h, mask, c)
        mx.eval([c.state for c in cache], [items[-1] for items in data] if local else [])
    states = [mx.contiguous(mx.concatenate(samples, axis=0)) for samples in data]
    if any(v.shape[0] != count for v in states):
        raise ValueError("Missing position")
    mx.eval(states)
    return freeze(cache, n), states


def probes(layer, sample):
    """Unrotated query content, suitable for src.orbit_fit.transport()."""
    a = layer.self_attn
    x = layer.input_layernorm(sample[None])
    result = a.q_norm(a.q_proj(x).reshape(1, sample.shape[0], a.n_heads, -1))
    return result[0].transpose(1, 0, 2)


def features(x, prev, gap, method):
    if method == "state":
        return x, mx.zeros_like(x)
    if method == "slope":
        return x, (x - prev) / gap
    if method == "two":
        return x, prev
    raise ValueError("Unknown estimator")


@dataclass(frozen=True)
class Path:
    method: str
    stop: int
    gap: int
    slopes: tuple
    eps: float

    @property
    def size(self):
        return sum(t.nbytes for t in self.slopes)

    def inputs(self, start, prior):
        prev = normalize(prior, self.eps) if self.method != "state" else None
        return features(normalize(start, self.eps), prev, self.gap, self.method)

    def predict(self, layer, inputs):
        if not self.stop <= layer <= self.stop + len(self.slopes):
            raise ValueError("Requested layer outside the fitted range")
        x, v = inputs
        if layer == self.stop:
            return x
        c = self.slopes[layer - self.stop - 1]
        z = x + c[0] * x + c[-1]
        if self.method != "state":
            z = z + c[1] * v
        return z


def fit(states, stop, gap, method, ridge=0.1, floor=1e-6, eps=1e-6):
    """Parallel coordinatewise ridge regressions of the integrated derivative."""
    if (
        not 1 <= gap <= stop < len(states)
        or not 0 < ridge < float("inf")
        or not 0 < floor < float("inf")
        or not 0 < eps < float("inf")
        or any(z.shape != states[0].shape or z.ndim != 2 or min(z.shape) < 1 for z in states)
    ):
        raise ValueError("Check depths, states or calibration scales")
    x, v = features(normalize(states[stop], eps), normalize(states[stop - gap], eps), gap, method)
    m, n = x.mean(0), v.mean(0)
    xc, vc = x - m, v - n

    def penalize(t):
        return t + ridge * mx.maximum(t, floor)

    a = penalize((xc * xc).mean(0))
    b = penalize((vc * vc).mean(0))
    d = (xc * vc).mean(0)
    det = a * b - d * d
    coeff = []
    for h in states[stop + 1 :]:
        delta = normalize(h, eps) - x
        c = delta.mean(0)
        y = delta - c
        rhs = (xc * y).mean(0)
        if method == "state":
            p = rhs / a
            z = mx.stack([p, c - p * m])
        else:
            rhs_v = (vc * y).mean(0)
            p = (b * rhs - d * rhs_v) / det
            r = (a * rhs_v - d * rhs) / det
            z = mx.stack([p, r, c - p * m - r * n])
        coeff.append(z)
    mx.eval(coeff)
    return Path(method, stop, gap, tuple(coeff), eps)
