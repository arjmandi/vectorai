"""Gather full projected row paths for attention only. Charge all duplicate work."""

from time import perf_counter as clock

import mlx.core as mx
import numpy as np

from .petal import check
from .petal_device import projection
from .petal_layout import Layout, groups


def gather(net, tree, labels, layout):
    h = net.model.embed_tokens(mx.array(tree.ids)[None])
    kept = mx.array(tree.leaves)
    path = mx.array(layout.paths)
    owner = mx.array(layout.restore)
    length = path.shape[1]
    mask = mx.arange(length)[:, None] >= mx.arange(length)[None, :]
    rows = []
    for layer in net.layers:
        attn = layer.self_attn
        x = layer.input_layernorm(h)
        n = h.shape[1]
        q = attn.q_norm(attn.q_proj(x).reshape(n, attn.n_heads, 128))
        k = attn.k_norm(attn.k_proj(x).reshape(n, attn.n_kv_heads, 128))
        v = attn.v_proj(x).reshape(n, attn.n_kv_heads, 128)
        q = attn.rope(q[path].transpose(0, 2, 1, 3))
        k = attn.rope(k[path].transpose(0, 2, 1, 3))
        v = v[path].transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=attn.scale, mask=mask)
        first = out.transpose(0, 2, 1, 3).reshape(-1, attn.n_heads * 128)[owner]
        u = h + attn.o_proj(first[None])
        h = u + layer.mlp(layer.post_attention_layernorm(u))
        rows.append(h[0, kept])
    return projection(net, rows, labels)


def measure(net, rows, labels, cap, expanded):
    results = []
    used = edges = peak = count = prompts = extra = peak_att = 0
    start = clock()
    work = 0.0
    for j, d in groups(rows, cap, expanded):
        check(j == prompts)
        n = len(d.ids)
        x = Layout.make(d)
        w = x.paths.size
        check((w <= expanded and n <= cap) or len(d.leaves) == 1)
        prompts += len(d.leaves)
        t = clock()
        y = gather(net, d, labels, x)
        mx.eval(y)
        results.append(np.asarray(y))
        work += clock() - t
        peak = max(n, peak)
        peak_att = max(w, peak_att)
        used += n
        edges += w * x.paths.shape[1]
        extra += w
        count += 1
    elapsed = clock() - start
    out = np.concatenate(results)
    check(out.shape == (len(rows), len(net.layers), len(labels)) and np.isfinite(out).all())
    return out, dict(
        prompts=prompts,
        logical=sum(map(len, rows)),
        physical=used,
        square=edges,
        blocks=count,
        peak=peak,
        compute=work,
        elapsed=elapsed,
        attention=extra,
        largest=peak_att,
    )
