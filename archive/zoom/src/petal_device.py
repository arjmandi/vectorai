"""MLX causal execution for sets of independent requests, with an explicit ancestry mask."""

from time import perf_counter as clock

import mlx.core as mx
import numpy as np

from .petal import blocks, check, pad


def prepare(model, labels):
    check(model.args.tie_word_embeddings and len(labels) > 1 and len(labels) == len(set(labels)))
    arr = model.model.embed_tokens(mx.array(labels, dtype=mx.int32)).astype(mx.float32)
    mx.eval(arr)
    return arr


def projection(net, rows, labels):
    return net.model.norm(mx.stack(rows, axis=1)).astype(mx.float32) @ labels.T


def basis(layer, positions, dtype):
    # The first half of each rotary pair starts at one, the second at zero.
    n = int(positions.max()) + 1
    half = 64
    v = mx.ones((1, 1, n, half), dtype)
    x = layer.self_attn.rope(mx.concatenate([v, mx.zeros_like(v)], axis=3))
    y = x[0, 0, mx.array(positions, dtype=mx.int32)][:, None, :]
    return mx.split(y, 2, axis=-1)


def rotate(h, cs):
    cos, sin = cs
    u, v = mx.split(h.astype(cos.dtype), 2, axis=-1)
    return mx.concatenate([u * cos - v * sin, v * cos + u * sin], axis=-1).astype(h.dtype)


def forward(net, tree, labels):
    h = net.model.embed_tokens(mx.array(tree.ids)[None])
    kept = mx.array(tree.leaves)
    mask = mx.array(tree.mask)
    cs = basis(
        net.layers[0], tree.positions, h.dtype if mx.default_device() == mx.cpu else mx.float32
    )
    rows = []
    for layer in net.layers:
        attn = layer.self_attn
        x = layer.input_layernorm(h)
        n = h.shape[1]
        q = attn.q_norm(attn.q_proj(x).reshape(n, attn.n_heads, 128))
        k = attn.k_norm(attn.k_proj(x).reshape(n, attn.n_kv_heads, 128))
        v = attn.v_proj(x).reshape(1, n, attn.n_kv_heads, 128).transpose(0, 2, 1, 3)
        q = rotate(q, cs).transpose(1, 0, 2)[None]
        k = rotate(k, cs).transpose(1, 0, 2)[None]
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=attn.scale, mask=mask)
        u = h + attn.o_proj(out.transpose(0, 2, 1, 3).reshape(1, n, -1))
        h = u + layer.mlp(layer.post_attention_layernorm(u))
        rows.append(h[0, kept])
    return projection(net, rows, labels)


def independent(net, seq, labels):
    lengths = np.array(list(map(len, seq)), dtype="i")
    check(len(seq) and np.all(lengths > 0))
    n = int(lengths.max())
    b = len(seq)
    ids = np.zeros((b, n), "i")
    for j, item in enumerate(seq):
        ids[j, : len(item)] = item
    h = net.model.embed_tokens(mx.array(ids))
    where = mx.arange(b)
    keep = mx.array(lengths - 1)
    mask = mx.arange(n)[:, None] >= mx.arange(n)[None, :]
    rows = []
    for layer in net.layers:
        h = layer(h, mask=mask, cache=None)
        rows.append(h[where, keep])
    return projection(net, rows, labels)


def run(net, rows, labels, cap, method="tree"):
    check(method in ("tree", "separate", "pad"))
    chunks = blocks(rows, cap) if method == "tree" else pad(rows, cap if method == "pad" else 1)
    results = []
    used = edges = peak = count = prompts = 0
    start = clock()
    work = 0.0
    for j, x in chunks:
        check(j == prompts)
        if method == "tree":
            n = len(x.ids)
            paid = n
            attention = n * n
            prompts += len(x.leaves)
            check(n <= cap or len(x.leaves) == 1)
        else:
            n = max(map(len, x))
            paid = n * len(x)
            attention = n * paid
            prompts += len(x)
        t = clock()
        y = (forward if method == "tree" else independent)(net, x, labels)
        mx.eval(y)
        results.append(np.asarray(y))
        work += clock() - t
        peak = max(n, peak)
        used += paid
        edges += attention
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
    )
