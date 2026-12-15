"""Question coefficients read a source-specific bank of endpoint fields."""

import torch
from torch import nn
from torch.nn import functional as F

from .absence_model import run
from .data import CACHE
from .fact_model import D, Writer
from .flow_model import Flow


def pattern(request):
    if not request.title:
        raise ValueError("The subject is required")
    return request.question.replace(request.title, "X")


class BGE(Writer):
    def __init__(self):
        super().__init__(12)
        self.out = nn.Identity()

    @torch.no_grad()
    def initial(self):
        from safetensors.torch import load_file

        data = load_file(CACHE / "bge" / "model.safetensors")
        for table, name in [
            (self.words, "word"),
            (self.positions, "position"),
            (self.segment, "token_type"),
        ]:
            table.weight.copy_(data[f"embeddings.{name}_embeddings.weight"])
        for attr in ("weight", "bias"):
            getattr(self.norm, attr).copy_(data["embeddings.LayerNorm." + attr])
        for i, block in enumerate(self.blocks):
            block.initial(data, f"encoder.layer.{i}.")
        return self.requires_grad_(False).eval()

    def forward(self, ids, types):
        x = self.words(ids) + self.segment(types) + self.positions.weight[: ids.shape[1]]
        return run(self.blocks, self.norm(x), ids != 0)[:, 0]

    @torch.inference_mode()
    def queries(self, texts, capacity=32):
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(CACHE / "bge" / "tokenizer.json"))
        tok.no_padding()
        tok.enable_truncation(max_length=128)
        enc = tok.encode_batch(texts)
        reps = torch.zeros((len(enc), D))
        order = sorted(range(len(enc)), key=lambda i: len(enc[i].ids))
        for a in range(0, len(order), capacity):
            which = order[a : a + capacity]
            x = torch.zeros((len(which), len(enc[which[-1]].ids)), dtype=torch.long)
            for i, j in enumerate(which):
                x[i, : len(enc[j].ids)] = torch.tensor(enc[j].ids)
            reps[which] = F.normalize(self(x, torch.zeros_like(x)), dim=-1)
        return reps


class Basis(Flow):
    """In joint mode the request affects the source encoder; otherwise the source stands alone."""

    def __init__(self, mode, width=64, depth=4, rank=32):
        if mode not in ("flow", "local", "joint"):
            raise ValueError(mode)
        super().__init__(width, depth, "local" if mode == "local" else "flow")
        self.mode = mode
        self.rank = rank
        self.out = nn.Linear(width, 2 * rank)
        self.question = nn.Sequential(
            nn.LayerNorm(D), nn.Dropout(0.10), nn.Linear(D, rank), nn.LayerNorm(rank)
        )
        self.base = nn.Linear(width, 2)
        self.inject = nn.Linear(rank, width) if mode == "joint" else None

    def write(self, ids, shape, coeff=None, steps=0):
        if self.mode != "joint":
            if coeff is not None:
                raise ValueError("Unnecessary question for a reusable document")
            x = self.encode(ids, shape, steps)
        else:
            if coeff is None:
                raise ValueError("Missing query")
            embed = (
                self.input(self.words(ids)) if self.cache is None else F.embedding(ids, self.cache)
            )
            x = self.dropout(
                embed
                + self.flag(shape)
                + self.position.weight[: ids.shape[1]]
                + self.inject(coeff)[:, None]
            )
            visible = (shape != 0).unsqueeze(-1)
            for layer in self.sections:
                x = layer(x, visible, steps)
            x = self.norm(x)
        x = self.dropout(x)
        return self.base(x), self.out(x).reshape(*ids.shape, 2, self.rank)

    def read(self, source, coeff):
        intercept, vectors = source
        return intercept + torch.einsum("bijk,bk->bij", vectors, coeff) * (self.rank**-0.5)

    def forward(self, ids, shape, questions, steps=0):
        q = self.question(questions)
        return self.read(self.write(ids, shape, q if self.inject is not None else None, steps), q)
