"""Grouped attention over head-dependent prefix lengths. Only padding has minus-infinite weight."""

from dataclasses import dataclass

import mlx.core as mx

from .folio_cache import Bank
from .folio_reader import letter_logits, tokens
from .match_budget import partition
from .spine_read import mask


@dataclass(frozen=True)
class Ragged:
    offset: int
    blocks: tuple
    sizes: tuple
    groups: tuple
    order: mx.array | None
    inverse: mx.array | None

    @property
    def useful(self):
        return sum(self.sizes)

    @property
    def slots(self):
        return sum(b.length * b.key.shape[0] for b in self.blocks)

    @property
    def size(self):
        indices = 0 if self.order is None else self.order.nbytes + self.inverse.nbytes
        return sum(b.size for b in self.blocks) + indices

    @property
    def length(self):
        return self.useful / len(self.sizes)

    def verify(self):
        if sorted(j for g in self.groups for j in g) != list(range(len(self.sizes))):
            raise ValueError("Missing or repeated head")
        tests = []
        for b, g in zip(self.blocks, self.groups, strict=True):
            if (
                not g
                or b.key.shape[0] != len(g)
                or b.offset != self.offset
                or b.length != max(self.sizes[i] for i in g)
            ):
                raise ValueError("Inconsistent segment")
            tests.extend([mx.isfinite(b.key).all(), mx.isfinite(b.value).all()])
            valid = mx.arange(b.length)[None, :] < mx.array([self.sizes[i] for i in g])[:, None]
            if b.bias is None:
                tests.append(valid.all())
            else:
                tests.append(mx.where(valid, mx.isfinite(b.bias), b.bias == -mx.inf).all())
        if not mx.all(mx.stack(tests)).item():
            raise ArithmeticError("Invalid heads or a finite padding logit")


def fill(x, n, value):
    if n == x.shape[0]:
        return x
    return mx.concatenate(
        [x, mx.full((n - x.shape[0], *x.shape[1:]), value, dtype=x.dtype)], axis=0
    )


def pack(offset, heads, fee, weighted=True):
    sizes = tuple(h.key.shape[0] for h in heads)
    plan = partition(sizes, fee)
    groups = tuple(tuple(sorted(g.heads)) for g in plan)
    blocks = []
    for group in groups:
        n = max(sizes[i] for i in group)
        k = mx.stack([fill(heads[i].key, n, 0) for i in group])
        v = mx.stack([fill(heads[i].value, n, 0) for i in group])
        bias = None
        if weighted or any(sizes[i] != n for i in group):
            bias = mx.stack([fill(heads[i].weight, n, -mx.inf) for i in group])
        blocks.append(Bank(offset, k, v, bias))
    idx = [j for g in groups for j in g]
    order = inverse = None
    if idx != list(range(len(sizes))):
        order = mx.array(idx, dtype=mx.int32)
        inverse = mx.argsort(order)
        mx.eval(order, inverse)
    mx.eval([v for b in blocks for v in b.arrays()])
    return Ragged(offset, tuple(blocks), sizes, groups, order, inverse)


def mix(cache, q, k, v, scale):
    """Attention with the same autoregressive suffix for all groups, possibly a shorter query tail."""
    n = len(cache.sizes)
    a = q.shape[2]
    width = q.shape[3]
    mult, rest = divmod(q.shape[1], n)
    if (
        q.shape[0] != 1
        or k.shape != v.shape
        or k.shape[1] != n
        or k.shape[2] < a
        or k.shape[-1] != width
        or rest
        or mult < 1
    ):
        raise ValueError("Wrong grouped head layout")
    prior = k.shape[2] - a
    if cache.order is not None:
        q = mx.take(q.reshape(1, n, mult, a, width), cache.order, axis=1).reshape(q.shape)
        k = mx.take(k, cache.order, axis=1)
        v = mx.take(v, cache.order, axis=1)
    output = []
    j = 0
    for b, g in zip(cache.blocks, cache.groups, strict=True):
        end = j + len(g)
        keys, values = b.update_and_fetch(k[:, j:end], v[:, j:end])
        part = q[:, mult * j : mult * end]
        bias = mask(b, a, prior, mult)
        output.append(
            mx.fast.scaled_dot_product_attention(part, keys, values, scale=scale, mask=bias)
        )
        j = end
    result = output[0] if len(output) == 1 else mx.concatenate(output, axis=1)
    if cache.inverse is not None:
        result = mx.take(result.reshape(1, n, mult, a, width), cache.inverse, axis=1).reshape(
            result.shape
        )
    return result


def block(layer, h, bank, skip=0, frozen=None):
    a = layer.self_attn
    active = h.shape[1]
    if skip < 0 or (frozen is not None and frozen.shape[1] != skip):
        raise ValueError("Invalid inactive positions")
    act = layer.input_layernorm(h)
    x = act if frozen is None else mx.concatenate([frozen, act], axis=1)
    count = x.shape[1]
    q = a.q_norm(a.q_proj(act).reshape(1, active, a.n_heads, -1)).transpose(0, 2, 1, 3)
    k = a.k_norm(a.k_proj(x).reshape(1, count, a.n_kv_heads, -1)).transpose(0, 2, 1, 3)
    v = a.v_proj(x).reshape(1, count, a.n_kv_heads, -1).transpose(0, 2, 1, 3)
    q = a.rope(q, offset=bank.offset + skip)
    k = a.rope(k, offset=bank.offset + skip - (count - active))
    z = mix(bank, q, k, v, a.scale)
    r = h + a.o_proj(z.transpose(0, 2, 1, 3).reshape(1, active, -1))
    return r + layer.mlp(layer.post_attention_layernorm(r))


def read(net, banks, ids, route=None, path=None, first=32):
    if len(banks) != len(net.layers):
        raise ValueError("Missing attention cache")
    if route is not None and (
        route.mode in ("two_first", "two_far")
        or route.stop > len(banks)
        or route.learned != (path is not None)
        or path is not None
        and (path.method != route.mode or path.stop != route.stop)
    ):
        raise ValueError("Unsupported ragged continuation")
    stop = len(banks) if route is None else route.stop
    b = 0 if route is None else max(len(ids) - route.tail, 0)
    h = net.model.embed_tokens(tokens(ids))
    prev = None
    for i in range(stop):
        if path is not None and i == stop - path.gap:
            prev = h[:, :b]
        h = block(net.layers[i], h, banks[i])
    if stop == len(banks) or route.mode == "early":
        return letter_logits(net, net.model.norm(h[:, -1:]), first)
    fixed = h[:, :b]
    state = path.inputs(fixed, prev) if path is not None and b else None
    h = h[:, b:]
    for i in range(stop, len(banks)):
        layer = net.layers[i]
        frozen = None
        if b and (state is not None or route.mode == "copy"):
            if i == stop or state is None:
                frozen = layer.input_layernorm(fixed)
            else:
                frozen = (path.predict(i, state) * layer.input_layernorm.weight).astype(h.dtype)
        h = block(layer, h, banks[i], b, frozen)
    return letter_logits(net, net.model.norm(h[:, -1:]), first)
