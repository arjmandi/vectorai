"""Repeat only the terminal queries assigned to a path. Expand all keys and values."""

from time import perf_counter as clock

import mlx.core as mx
import numpy as np

from .petal import check
from .petal_device import projection
from .petal_layout import groups
from .petal_owner import Owner


def execute(net, tree, labels, owner):
    index = tuple((mx.array(f.keys), mx.array(f.queries), mx.array(f.mask)) for f in owner.strips)
    h = net.model.embed_tokens(mx.array(tree.ids)[None])
    kept = mx.array(tree.leaves)
    back = mx.array(owner.restore)
    rows = []
    for layer in net.layers:
        attn = layer.self_attn
        x = layer.input_layernorm(h)
        n = h.shape[1]
        q = attn.q_norm(attn.q_proj(x).reshape(n, attn.n_heads, 128))
        k = attn.k_norm(attn.k_proj(x).reshape(n, attn.n_kv_heads, 128))
        v = attn.v_proj(x).reshape(n, attn.n_kv_heads, 128)
        outputs = []
        for path, uid, mask in index:
            # Rotate with the native primitive before discarding the redundant queries.
            fq = attn.rope(q[path].transpose(0, 2, 1, 3))
            uq = fq.transpose(0, 2, 1, 3).reshape(-1, attn.n_heads, 128)[uid].transpose(0, 2, 1, 3)
            fk = attn.rope(k[path].transpose(0, 2, 1, 3))
            fv = v[path].transpose(0, 2, 1, 3)
            out = mx.fast.scaled_dot_product_attention(uq, fk, fv, scale=attn.scale, mask=mask)
            outputs.append(out.transpose(0, 2, 1, 3).reshape(-1, attn.n_heads * 128))
        first = mx.concatenate(outputs, axis=0)[back]
        u = h + attn.o_proj(first[None])
        h = u + layer.mlp(layer.post_attention_layernorm(u))
        rows.append(h[0, kept])
    return projection(net, rows, labels)


def measure(net, rows, labels, cap, expanded, last=False, verify=False):
    results = []
    used = edges = peak = count = prompts = extra = peak_att = paid = 0
    start = clock()
    work = 0.0
    for j, d in groups(rows, cap, expanded):
        check(j == prompts)
        n = len(d.ids)
        x = Owner.make(d, last)
        if verify:
            x.verify(d)
        w = sum(t.keys.size for t in x.strips)
        check((w <= expanded and n <= cap) or len(d.leaves) == 1)
        prompts += len(d.leaves)
        t = clock()
        y = execute(net, d, labels, x)
        mx.eval(y)
        results.append(np.asarray(y))
        work += clock() - t
        peak = max(n, peak)
        peak_att = max(w, peak_att)
        used += n
        edges += sum(v.products for v in x.strips)
        extra += w
        paid += sum(v.queries.size for v in x.strips)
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
        queries=paid,
    )
