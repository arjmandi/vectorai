"""Literal question prefix, fixed prefill and branches with unshared past-state access."""

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from .hazel_flow import Layout, edges, output_targets
from .petal import check


class Capture:
    offset = 0

    def update_and_fetch(self, key, value):
        self.key = key
        self.value = value
        return key, value


@dataclass
class Memory:
    offset: int
    key: mx.array
    value: mx.array

    def update_and_fetch(self, keys, values):
        # The suffix is observed only by its own continuation.
        check(
            self.offset == self.key.shape[2] and keys.shape == values.shape and keys.shape[0] == 1
        )
        return mx.concatenate([self.key, keys], axis=2), mx.concatenate(
            [self.value, values], axis=2
        )


def independent(net, ids):
    n = len(ids)
    m = mx.arange(n)[:, None] >= mx.arange(n)[None, :]
    return net.model(mx.array([ids], mx.int32), mask=m)[0]


def common(net, ids):
    n = len(ids)
    m = mx.arange(n)[:, None] >= mx.arange(n)[None, :]
    temp = [Capture() for _ in net.layers]
    x = net.model(mx.array([ids], mx.int32), mask=m, cache=temp)[0, -1:]
    bank = [Memory(n, t.key, t.value) for t in temp]
    mx.eval(x, *(v for t in bank for v in (t.key, t.value)))
    return x, bank


def attach(net, bank, suffix):
    check(len(suffix) > 0)
    n = bank[0].offset
    m = mx.arange(n + len(suffix))[None, :] <= n + mx.arange(len(suffix))[:, None]
    return net.model(mx.array([suffix], mx.int32), mask=m, cache=bank)[0]


def conditional(net, h, arcs):
    """At each requested state return queried logits minus the full vocabulary log-sum."""
    check(h.ndim == 2 and len(arcs) > 0 and (np.diff(arcs[:, 0]) >= 0).all())
    check(arcs[0, 0] >= 0 and arcs[-1, 0] < len(h))
    logp = []
    for j in range(0, len(h), 64):
        e = arcs[(arcs[:, 0] >= j) & (arcs[:, 0] < j + 64)]
        if len(e) == 0:
            continue
        x = net.model.embed_tokens.as_linear(h[j : j + 64]).astype(mx.float32)
        r = mx.array(e[:, 0] - j, mx.int32)
        t = mx.array(e[:, 1], mx.int32)
        y = x[r, t] - mx.logsumexp(x, axis=1)[r]
        mx.eval(y)
        logp.append(np.asarray(y).copy())
    out = np.concatenate(logp)
    check(out.shape == (len(arcs),) and np.isfinite(out).all() and (out <= 1e-5).all())
    return out


def rotate(attn, x, groups, n):
    """All states of depth d use rotary coordinate prefill+d-1, independent of order."""
    rows = []
    for d, (a, b) in enumerate(zip(groups[:-1], groups[1:], strict=True)):
        y = attn.rope(x[a:b, :, None, :], offset=n + d)
        rows.append(y[:, :, 0, :])
    return mx.concatenate(rows, axis=0).transpose(1, 0, 2)[None]


def fork(net, bank, layout):
    n = bank[0].offset
    a = len(layout.ids)
    m = mx.array(np.column_stack([np.ones((a, n), bool), layout.mask]))
    h = net.model.embed_tokens(mx.array(layout.ids, mx.int32)[None])
    for layer, old in zip(net.layers, bank, strict=True):
        x = layer.input_layernorm(h)
        attn = layer.self_attn
        q = attn.q_norm(attn.q_proj(x).reshape(a, attn.n_heads, 128))
        k = attn.k_norm(attn.k_proj(x).reshape(a, attn.n_kv_heads, 128))
        v = attn.v_proj(x).reshape(1, a, attn.n_kv_heads, 128).transpose(0, 2, 1, 3)
        q = rotate(attn, q, layout.groups, n)
        k = rotate(attn, k, layout.groups, n)
        k, v = old.update_and_fetch(k, v)
        z = mx.fast.scaled_dot_product_attention(q, k, v, scale=attn.scale, mask=m)
        mid = h + attn.o_proj(z.transpose(0, 2, 1, 3).reshape(1, a, -1))
        h = mid + layer.mlp(layer.post_attention_layernorm(mid))
    return net.model.norm(h)[0]


def opening(net, bank, root, tree):
    layout = Layout.make(tree)
    arcs = edges(tree)
    h = root if not len(layout.ids) else mx.concatenate([root, fork(net, bank, layout)])
    mx.eval(h)
    logp = conditional(net, h, arcs)
    return layout, h, logp


def read_ends(net, bank, items):
    hs = []
    for v in items:
        y = attach(net, bank, v.ids)
        mx.eval(y)
        hs.append(y)
    positions, arcs = output_targets(items)
    h = mx.concatenate(hs)[mx.array(positions)]
    return conditional(net, h, arcs).reshape(-1, 2)


def reference(net, bank, ids, tree, chosen, full=False):
    """One ordinary completion per supplied branch, including its whole history."""
    arc = edges(tree)
    out = np.zeros(len(arc), "f")
    who = tree.parents()
    for k in chosen:
        path = tree.tokens[k]
        h = independent(net, [*ids, *path]) if (not path or full) else attach(net, bank, path)
        i = who.index(k)
        active = arc[:, 0] == i
        labels = arc[active].copy()
        labels[:, 0] = 0
        out[active] = conditional(net, h[-1:], labels)
    return out


def check_siblings(net, bank, root, tree, layout, logp):
    check(len(layout.ids) >= 2)
    # Choose the root child with the largest descendant subtree.
    k = int(layout.mask.sum(0).argmax())
    edit = layout.ids.copy()
    edit[k] = (edit[k] + 777) % 151643
    alternate = Layout(edit, layout.paths, layout.mask, layout.groups)
    arcs = edges(tree)
    h = mx.concatenate([root, fork(net, bank, alternate)])
    changed = conditional(net, h, arcs)
    used = np.r_[False, layout.mask[:, k]][arcs[:, 0]]
    check(used.any() and (~used).any() and np.any(changed[used] != logp[used]))
    return dict(
        edited=k,
        affected=int(used.sum()),
        unrelated=int((~used).sum()),
        altered=int((changed[~used] != logp[~used]).sum()),
        leak=np.abs(changed[~used] - logp[~used]).max(),
        response=np.abs(changed[used] - logp[used]).max(),
    )
