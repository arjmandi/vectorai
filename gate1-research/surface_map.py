"""Case-sensitive public alternative tests, using only the supplied continuous states."""

import math

import numpy as np
from qa_flow import probability
from qa_head import norm
from surface_public import DEPTH, FIRST, LAST, WINDOW, D, directions, embeddings


def highest(x, d, k=5):
    """Fixed public trials, search in blocks to bound live storage."""
    out = []
    for i in range(0, len(x), 96):
        scores = x[i : i + 96] @ d[FIRST:LAST].T
        a = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        y = np.take_along_axis(scores, a, axis=1)
        order = np.argsort(-y, axis=1, kind="stable")
        out.append(np.take_along_axis(a, order, axis=1) + FIRST)
    return np.concatenate(out)


def conditional(model, x, trials):
    """Each trial uses its own query, self key and self value with current neighbors."""
    import torch

    out = []
    with torch.inference_mode():
        net = model.roberta
        w = net.embeddings.word_embeddings.weight
        for start in range(0, len(x), 4 * WINDOW):
            t = trials[start : start + 4 * WINDOW]
            n, k, d = t.shape
            assert d == D
            width = min(WINDOW, n)
            b = (n + width - 1) // width
            z = w.new_empty(b, width + 2, d)
            z[:] = w[1]
            z[:, 0] = w[0]
            idx = torch.arange(n)
            z[idx // width, 1 + idx % width] = torch.as_tensor(x[start : start + n], dtype=w.dtype)
            lengths = torch.tensor([width] * (b - 1) + [n - (b - 1) * width])
            z[torch.arange(b), lengths + 1] = w[2]
            pad = torch.arange(width + 2)[None, :] >= lengths[:, None] + 2
            mask = pad[:, None, None, :].to(z.dtype) * torch.finfo(z.dtype).min
            pos = (2 + torch.arange(width + 2)[None, :]).expand(b, -1).masked_fill(pad, 1)
            base = net.embeddings(inputs_embeds=z, position_ids=pos)
            own = (3 + idx % width)[:, None].expand(n, k)
            hid = net.embeddings(inputs_embeds=torch.as_tensor(t, dtype=w.dtype), position_ids=own)
            if n < b * width:
                hid = torch.cat([hid, hid.new_zeros(b * width - n, k, d)])
            hid = hid.reshape(b, width * k, d)
            rows = torch.arange(1, width + 1).repeat_interleave(k)
            for mod in net.encoder.layer[:DEPTH]:
                att = mod.attention.self
                heads = att.num_attention_heads
                axis = att.attention_head_size

                def split(a, h=heads, e=axis, batch=b):
                    return a.view(batch, -1, h, e).transpose(1, 2)

                query = split(att.query(hid))
                key = split(att.key(base))
                value = split(att.value(base))
                self_key = split(att.key(hid))
                self_value = split(att.value(hid))
                scores = query @ key.transpose(-1, -2)
                ix = rows[None, None, :, None].expand(b, heads, -1, 1)
                scores.scatter_(-1, ix, (query * self_key).sum(-1, keepdim=True))
                a = torch.softmax(scores / math.sqrt(axis) + mask, dim=-1)
                update = a @ value + a.gather(-1, ix) * (self_value - value[:, :, rows, :])
                attended = update.transpose(1, 2).reshape(b, -1, d)
                hid = mod.feed_forward_chunk(mod.attention.output(attended, hid))
                base = mod(base, attention_mask=mask)[0]
            out.append(hid.reshape(-1, k, d)[:n].contiguous().numpy())
    return np.concatenate(out)


def project(h, model, p, d, temperature=8.0, k=5):
    """Soft correction by testing a shortlist against full input states."""
    x = directions(h, p)
    a = highest(x, d, k)
    t = embeddings(model)[a]
    q = probability(32.0 * (d[a] * x[:, None, :]).sum(2))
    neighbors = np.einsum("nk,nkd->nd", q, t)
    trial = conditional(model, neighbors, t)
    errors = ((trial - h[:, None, :]) ** 2).sum(2)
    soft = probability(-errors / temperature)
    direction = norm(np.einsum("nk,nkd->nd", soft, d[a]))
    return direction, a, errors
