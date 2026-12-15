"""A small article writer. No token in the request is visible to the encoder."""

import torch
from torch import nn
from torch.nn import functional as F

from .data import CACHE
from .fact_codec import RELATIONS

D = 384
H = 12


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(D, 3 * D)
        self.out = nn.Linear(D, D)
        self.first = nn.LayerNorm(D, eps=1e-12)
        self.up = nn.Linear(D, 4 * D)
        self.down = nn.Linear(4 * D, D)
        self.second = nn.LayerNorm(D, eps=1e-12)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, mask):
        b, s, _ = x.shape
        q, k, v = self.qkv(x).view(b, s, 3, H, D // H).permute(2, 0, 3, 1, 4).unbind()
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = self.first(x + self.dropout(self.out(y.transpose(1, 2).reshape(b, s, D))))
        return self.second(x + self.dropout(self.down(F.gelu(self.up(x)))))

    def initial(self, d, prefix):
        for suffix in ("weight", "bias"):
            parts = [d[prefix + f"attention.self.{k}.{suffix}"] for k in ("query", "key", "value")]
            getattr(self.qkv, suffix).copy_(torch.cat(parts))
            for layer, source in [
                (self.out, "attention.output.dense"),
                (self.first, "attention.output.LayerNorm"),
                (self.up, "intermediate.dense"),
                (self.down, "output.dense"),
                (self.second, "output.LayerNorm"),
            ]:
                getattr(layer, suffix).copy_(d[prefix + source + "." + suffix])


class Writer(nn.Module):
    def __init__(self, depth=6):
        super().__init__()
        self.words = nn.Embedding(30522, D, padding_idx=0)
        self.words.weight.requires_grad_(False)
        self.positions = nn.Embedding(512, D)
        self.segment = nn.Embedding(2, D)
        self.case = nn.Embedding(11, D, padding_idx=0)
        nn.init.zeros_(self.case.weight)
        self.norm = nn.LayerNorm(D, eps=1e-12)
        self.blocks = nn.ModuleList([Block() for _ in range(depth)])
        self.dropout = nn.Dropout(0.1)
        self.out = nn.Linear(D, 2 * len(RELATIONS))

    @torch.no_grad()
    def initial(self, base="msmarco"):
        from safetensors.torch import load_file

        d = load_file(CACHE / base / "model.safetensors")
        for table, name in [
            (self.words, "word"),
            (self.positions, "position"),
            (self.segment, "token_type"),
        ]:
            table.weight.copy_(d[f"bert.embeddings.{name}_embeddings.weight"])
        for suffix in ("weight", "bias"):
            getattr(self.norm, suffix).copy_(d["bert.embeddings.LayerNorm." + suffix])
        for i, block in enumerate(self.blocks):
            block.initial(d, f"bert.encoder.layer.{i}.")
        return self

    def encode(self, ids, shape):
        segment = (shape > 1).long()
        x = (
            self.words(ids)
            + self.segment(segment)
            + self.positions.weight[: ids.shape[1]]
            + self.case(shape)
        )
        x = self.dropout(self.norm(x))
        mask = (shape != 0)[:, None, None, :]
        for block in self.blocks:
            x = block(x, mask)
        return x

    def forward(self, ids, shape):
        x = self.encode(ids, shape)
        return self.out(self.dropout(x)).view(*ids.shape, len(RELATIONS), 2)


def loss(outputs, lines, labels, mode):
    """Average over aligned locations, with separate likelihoods for the two endpoints."""
    article, relation, start, end = labels.T
    z = outputs.permute(0, 2, 1, 3)[article, relation]
    here = lines[article]
    y = F.log_softmax(z.masked_fill((here < 0).unsqueeze(-1), -1e4), dim=1)
    if mode == "span":
        selected = torch.gather(y, 1, torch.stack([start, end], dim=1)[:, None, :])[:, 0]
        return -selected.mean()
    chosen = here.gather(1, start[:, None])
    if mode == "line":
        return -torch.logsumexp(y.masked_fill((here != chosen).unsqueeze(-1), -1e4), 1).mean()
    raise ValueError(mode)
