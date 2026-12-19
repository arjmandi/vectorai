"""Greedy decoding with one cross-attention projection per row and compact active replies."""

import torch

from .freesia import MAX_NEW, batches
from .guten import check
from .magnolia_device import Memory, heads, merge


def store(rows, slots=3000):
    pos = 0
    for ix in batches(rows, 24, slots):
        check(ix == list(range(pos, pos + len(ix))))
        pos += len(ix)
        yield ix
    check(pos == len(rows))


@torch.inference_mode()
def generate(net, rows, max_new=MAX_NEW):
    check(len(rows) > 0 and 1 <= max_new <= MAX_NEW)
    mem = Memory(net)
    d = mem.dec
    n = len(rows)
    order = sorted(range(n), key=lambda j: len(rows[j]))
    keys = [rows[i] for i in order]
    x = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(v) for v in keys], batch_first=True, padding_value=0
    )
    check(int(x.min()) >= 0)
    visible = x.ne(0)
    check(visible.any(1).all().item())
    # The first four axes of each pair of projections are row, key/value, memory position, head.
    size = x.shape[1]
    bank = torch.zeros(n, 8, 2, size, 6, 64)
    for ix in store(keys):
        sl = slice(ix[0], ix[-1] + 1)
        w = len(keys[ix[-1]])
        h = net.encoder(input_ids=x[sl, :w], attention_mask=visible[sl, :w]).last_hidden_state
        for ell, layer in enumerate(d.block):
            ca = layer.layer[1].EncDecAttention
            for kind, f in enumerate((ca.k, ca.v)):
                bank[sl, ell, kind, :w] = f(h).reshape(len(ix), w, 6, 64)
    mask = ~visible[:, None, None, :]
    bias = d.block[0].layer[0].SelfAttention.compute_bias(max_new, max_new)
    saved = torch.empty((n, 8, 2, max_new, 6, 64))
    tok = torch.zeros((n, 1), dtype=torch.long)
    result = [[] for _ in range(n)]
    min_gap = float("inf")
    scheduled = used = 0
    for t in range(max_new):
        h = d.embed_tokens(tok)
        cur = len(tok)
        scheduled += cur
        diag = bias[:, :, t : t + 1, : t + 1]
        for ell, layer in enumerate(d.block):
            left, cross, ff = layer.layer
            la = left.SelfAttention
            y = left.layer_norm(h)
            saved[:, ell, 0, t] = la.k(y).view(cur, 6, 64)
            saved[:, ell, 1, t] = la.v(y).view(cur, 6, 64)
            k = saved[:, ell, 0, : t + 1].transpose(1, 2)
            v = saved[:, ell, 1, : t + 1].transpose(1, 2)
            loc = heads(la.q(y)) @ k.transpose(-2, -1)
            h = h + la.o(merge((loc + diag).softmax(-1) @ v))
            ca = cross.EncDecAttention
            kk = bank[:, ell, 0].transpose(1, 2)
            vv = bank[:, ell, 1].transpose(1, 2)
            raw = heads(ca.q(cross.layer_norm(h))) @ kk.transpose(-2, -1)
            v = raw.masked_fill(mask, -torch.inf).softmax(-1)
            h = ff(h + ca.o(merge(v @ vv)))
        logits = net.lm_head(d.final_layer_norm(h))[:, 0]
        check(bool(logits.isfinite().all()))
        best = logits.argmax(-1)
        top = logits.topk(2, dim=-1).values
        min_gap = min(min_gap, float((top[:, 0] - top[:, 1]).amin()))
        active = []
        for j, (ix, a) in enumerate(zip(order, best.tolist(), strict=True)):
            if result[ix] and result[ix][-1] == 1:
                continue
            result[ix].append(a)
            used += 1
            if a != 1:
                active.append(j)
        if not active or t + 1 == max_new:
            break
        tok = best[:, None]
        # Only repack cross keys at geometric reductions in population.
        if len(active) * 2 <= len(order):
            order = [order[j] for j in active]
            sel = torch.tensor(active)
            tok = tok.index_select(0, sel)
            bank = bank.index_select(0, sel)
            mask = mask.index_select(0, sel)
            saved = saved.index_select(0, sel)
    check(
        sum(map(len, result)) == used
        and all(v and (v[-1] == 1 or len(v) == max_new) for v in result)
    )
    return list(map(tuple, result)), dict(
        min_gap=min_gap, used=used, scheduled=scheduled, padded=n * size
    )
