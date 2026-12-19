"""Shared encoder for a fixed menu. A readout can run on any subset of the windows."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .clause_data import CACHE, stack


class Output(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(768)
        self.down = nn.Linear(768, 384)
        self.proj = nn.Sequential(
            nn.GELU(), nn.LayerNorm(384), nn.Dropout(0.12), nn.Linear(384, 17 * 4)
        )
        nn.init.normal_(self.proj[-1].weight, 0, 0.02)

    def forward(self, h, last, tok, count):
        h = h.reshape(-1, h.shape[-1])
        pooled = torch.segment_reduce(h.index_select(0, tok), "mean", lengths=count)
        z = self.norm(torch.cat([pooled, h.index_select(0, last)], -1))
        return self.proj(self.down(z)).reshape(len(count), 17, 4)


class Shared(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import AutoModel

        self.net = AutoModel.from_pretrained(CACHE.parent / "bge", local_files_only=True)
        self.first = Output()
        self.second = Output()

    def forward(self, parts):
        ids, refs, prev, last, tok, count = map(torch.from_numpy, stack(parts))
        out = self.net(input_ids=ids, attention_mask=(ids != 0).long(), output_hidden_states=True)
        early = self.first(out.hidden_states[6], last, tok, count)
        late = self.second(out.last_hidden_state, last, tok, count)
        return refs, prev, torch.stack([early, late])


def targets(book, answers):
    # A rare sign gets extra weight only among the relevant spans of that topic.
    polarity = np.repeat(answers.tag, np.diff(book.ptr), axis=0)
    marked = answers.marked
    e = (marked & (polarity == 1)).sum(0)
    c = (marked & (polarity == 2)).sum(0)

    def weight(q):
        return np.minimum(5, (e + c + 4) / (2 * (q + 2)))

    out = np.stack(
        [
            marked,
            polarity == 1,
            np.where(polarity == 1, weight(e), weight(c)),
            np.roll(marked, 1, axis=0),
        ],
        -1,
    ).astype("f")
    return torch.from_numpy(out)


def objective(result, answers):
    refs, prev, pred = result
    y, pos, fee, seen = answers[refs].unbind(-1)
    scores, sign, no, yes = pred.unbind(-1)
    wt = 1 + y * 5

    def loss(a, b):
        return F.softplus(a) - a * b

    evidence = wt * loss(scores, y)
    pair = wt * loss(no + seen * (yes - no), y) * prev[:, None]
    polarity = 6 * fee * y * loss(sign, pos)
    value = (evidence + polarity + 0.35 * pair).sum((1, 2))
    return (0.35 * value[0] + value[1]) / 17


@torch.inference_mode()
def predict(net, bags, n):
    net.eval()
    out = np.full((2, n, 17, 4), np.nan, "f")
    for parts in bags:
        refs, _, pred = net(parts)
        out[:, refs.numpy()] = pred.numpy()
    assert np.isfinite(out).all()
    return out
