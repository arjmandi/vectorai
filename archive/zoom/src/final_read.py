"""Limit a final full attention block to one requested output position."""

import torch
from torch.nn.functional import linear, scaled_dot_product_attention


def finish(x, layer, cos, sin, allowed):
    """No other position will be consumed after this layer. The CLS query is at zero."""
    attention = layer.attn
    h = layer.attn_norm(x)
    n, m, d = h.shape
    if (
        layer.training
        or layer.attention_type != "full_attention"
        or attention.Wqkv.bias is not None
        or cos.shape != (1, m, attention.head_dim)
        or sin.shape != cos.shape
        or allowed.shape != (n, 1, 1, m)
        or allowed.dtype != torch.bool
    ):
        raise ValueError("Check frozen full-attention model and mask")
    w = attention.Wqkv.weight
    q = linear(h[:, :1], w[:d]).reshape(n, 1, -1, attention.head_dim).transpose(1, 2)
    kv = linear(h, w[d:]).reshape(n, m, 2, -1, attention.head_dim)
    k, v = (z.transpose(1, 2) for z in kv.unbind(2))

    def rotate(a):
        u, z = a.chunk(2, -1)
        return a * cos[:, None, : a.shape[2]] + torch.cat((-z, u), -1) * sin[:, None, : a.shape[2]]

    out = scaled_dot_product_attention(rotate(q), rotate(k), v, attn_mask=allowed)
    result = x[:, :1] + attention.Wo(out.transpose(1, 2).reshape(n, 1, d))
    return result + layer.mlp(layer.mlp_norm(result))


@torch.inference_mode()
def score(net, ids):
    """Use all previous layers including all local and global attentions, skip dead outputs."""
    if net.training or ids.ndim != 2 or ids.shape[1] < 2:
        raise ValueError("Frozen weights and full token sequences required")
    model = net[0].model
    x = model.embeddings(input_ids=ids)
    pos = torch.arange(ids.shape[1])
    rot = {name: model.rotary_emb(x, pos[None], name) for name in set(model.config.layer_types)}
    full = (ids != model.config.pad_token_id)[:, None, None]
    radius = model.config.local_attention // 2
    around = full & (torch.abs(pos[:, None] - pos[None]) <= radius)
    mask = {"full_attention": full, "sliding_attention": around}
    for layer in model.layers[:-1]:
        name = layer.attention_type
        x = layer(x, attention_mask=mask[name], position_embeddings=rot[name])
    h = finish(x, model.layers[-1], *rot["full_attention"], full)
    z = model.final_norm(h[:, 0])
    z = net[2].activation_function(net[2].linear(z))
    return net[4].linear(net[3].norm(z))[:, 0]
