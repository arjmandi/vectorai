"""Case-sensitive public transformer. Decoder-side functions have no document I/O."""

from pathlib import Path

import numpy as np
from qa_head import best, inverse, norm, starts

WINDOW = 128
D = 768
DEPTH = 3
FIRST = 4
LAST = 50264


def tokenizer(root):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    root = Path(root)
    tok = Tokenizer(models.BPE.from_file(str(root / "vocab.json"), str(root / "merges.txt")))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    assert tok.get_vocab_size() == LAST + 1 and tok.id_to_token(LAST) == "<mask>"
    return tok


def load(root):
    import torch
    from transformers import AutoModelForQuestionAnswering

    torch.set_num_threads(2)
    return AutoModelForQuestionAnswering.from_pretrained(
        root, local_files_only=True, use_safetensors=True, attn_implementation="eager"
    ).eval()


def embeddings(model):
    return model.roberta.embeddings.word_embeddings.weight.detach().numpy()


def context(model, x, depth=DEPTH):
    """First three blocks, fixed absolute positions, separate windows and end markers."""
    import torch

    if not 0 < len(x) or x.ndim != 2 or x.shape[1] != D:
        raise ValueError("Nonempty embedding matrix required")
    out = []
    with torch.inference_mode():
        net = model.roberta
        w = net.embeddings.word_embeddings.weight
        for start in range(0, len(x), WINDOW * 8):
            b = x[start : start + WINDOW * 8]
            n = len(b)
            width = min(WINDOW, n)
            rows = torch.arange(n)
            batch = (n + width - 1) // width
            z = w.new_empty(batch, width + 2, D)
            z[:] = w[1]
            z[:, 0] = w[0]
            z[rows // width, 1 + rows % width] = torch.as_tensor(b, dtype=w.dtype)
            lengths = torch.tensor([width] * (batch - 1) + [n - (batch - 1) * width])
            z[torch.arange(batch), lengths + 1] = w[2]
            pad = torch.arange(width + 2)[None, :] >= lengths[:, None] + 2
            mask = pad[:, None, None, :].to(z.dtype) * torch.finfo(z.dtype).min
            positions = (2 + torch.arange(width + 2)[None, :]).expand(batch, -1).masked_fill(pad, 1)
            h = net.embeddings(inputs_embeds=z, position_ids=positions)
            for mod in net.encoder.layer[:depth]:
                h = mod(h, attention_mask=mask)[0]
            out.append(h[:, 1:-1].reshape(-1, D)[:n].contiguous().numpy())
    return np.concatenate(out)


def lookup(vec, center):
    d = np.empty_like(vec)
    for j in range(0, len(vec), 2048):
        d[j : j + 2048] = norm(vec[j : j + 2048] - center)
    d[:FIRST] = 0
    d[LAST:] = 0
    return d


def directions(h, p):
    return norm(inverse(h, p) - p["center"])


def nearest(x, d):
    return np.concatenate(
        [(x[j : j + 128] @ d.T)[:, FIRST:LAST].argmax(1) + FIRST for j in range(0, len(x), 128)]
    )


def correct(h, p, model, d, beta=32.0, alpha=0.25):
    """Continuous bias estimate shared by both writers and readers."""
    x = directions(h, p)
    v = embeddings(model)
    y = []
    for j in range(0, len(x), 128):
        scores = beta * (x[j : j + 128] @ d[FIRST:LAST].T)
        a = np.exp(scores - scores.max(1, keepdims=True))
        y.append((a / a.sum(1, keepdims=True)) @ v[FIRST:LAST])
    mix = np.concatenate(y)
    return norm(x + alpha * (norm(mix - p["center"]) - directions(context(model, mix), p)))


def spans(model, tok, ids, questions):
    """Run the full extractive model on each reconstruction, with no passage selection."""
    import torch

    if not len(questions):
        return np.empty((0, 2), int)
    jobs = []
    for j, q in enumerate(questions):
        query = tok.encode(q, add_special_tokens=False).ids[:188]
        pre = [0, *query, 2, 2]
        for lo in starts(len(ids), 318, 238):
            block = ids[lo : lo + 318]
            jobs.append((j, lo, len(pre), len(block), [*pre, *block, 2]))
    found = [(-np.inf, -1, -1)] * len(questions)
    with torch.inference_mode():
        for start in range(0, len(jobs), 4):
            chunk = jobs[start : start + 4]
            n = max(len(r[-1]) for r in chunk)
            assert n <= 512
            batch = torch.ones(len(chunk), n, dtype=torch.long)
            mask = torch.zeros_like(batch)
            for i, (_, _, _, _, row) in enumerate(chunk):
                batch[i, : len(row)] = torch.as_tensor(row, dtype=torch.long)
                mask[i, : len(row)] = 1
            r = model(input_ids=batch, attention_mask=mask)
            a, b = r.start_logits.numpy(), r.end_logits.numpy()
            for i, (j, lo, begin, num, _) in enumerate(chunk):
                x, y, val = best(a[i, begin : begin + num], b[i, begin : begin + num])
                rank = val - float(a[i, 0] + b[i, 0])
                if rank > found[j][0]:
                    found[j] = (rank, x + lo, y + lo)
    return np.asarray([a[1:] for a in found], int)
