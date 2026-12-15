"""Independent tags, globally normalized tags and a direct interval endpoint writer."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .absence_field import Sum
from .absence_model import run
from .data import CACHE
from .enumeration import pack, supervision
from .fact_model import D, Writer

MODELS = ("ends", "bio", "chain")


def equivalent(logits):
    """Write any legal BIO path as the sum of opening and closing scores."""
    outside, begin, inner = logits.double().unbind(-1)
    movement = (inner - outside).cumsum(-1)
    return torch.stack((begin - outside - movement, movement), dim=-1).to(logits.dtype)


def objective(method, output, mask, tags, marked):
    sizes = mask.sum(1)
    if method not in MODELS or (sizes == 0).any():
        raise ValueError("Check objective")
    if method == "bio":
        penalty = F.cross_entropy(output.transpose(1, 2), tags, reduction="none")
        return penalty.sum(1) / sizes
    scores = equivalent(output) if method == "chain" else output
    log_z = Sum.apply(scores, mask, True)
    truth = (scores * marked).sum((1, 2))
    return (log_z - truth) / sizes


class Network(Writer):
    def __init__(self, method):
        if method not in MODELS:
            raise ValueError("Unknown reader")
        super().__init__(depth=12)
        del self.case
        self.method = method
        self.out = nn.Linear(D, 2 if method == "ends" else 3)
        nn.init.normal_(self.out.weight, std=0.02)
        nn.init.zeros_(self.out.bias)

    @torch.no_grad()
    def initial(self, base="reader"):
        from safetensors.torch import load_file

        super().initial(base)
        if self.method == "ends":
            d = load_file(CACHE / base / "model.safetensors")
            for key in ("weight", "bias"):
                getattr(self.out, key).copy_(d["qa_outputs." + key])
        return self

    def encode(self, ids, shape):
        embedded = (
            self.words(ids)
            + self.positions.weight[: ids.shape[1]]
            + self.segment((shape > 1).long())
        )
        x = self.dropout(self.norm(embedded))
        return run(self.blocks, x, shape != 0)

    def forward(self, ids, shape, locations):
        owner, first, last = locations
        values = self.out(self.dropout(self.encode(ids, shape)))
        if self.method != "ends":
            return values[owner, first]
        a = values[owner, first, 0]
        b = values[owner, last, 1]
        return torch.stack((a, b), dim=-1) - values[owner, 0]


def tensor(inputs):
    return tuple(torch.from_numpy(x) for x in pack(inputs))


def loss(model, inputs, labels):
    ids, shape, locations, mask = tensor(inputs)
    gold = (torch.from_numpy(a) for a in supervision(labels, mask.size(1)))
    terms = objective(model.method, model(ids, shape, locations), mask, *gold)
    return terms, int(ids.numel())


@torch.inference_mode()
def emit(model, inputs):
    if model.training:
        raise ValueError("Disable dropout before inference")
    ids, shape, locations, mask = tensor(inputs)
    output = model(ids, shape, locations).numpy()
    if not np.isfinite(output).all():
        raise ArithmeticError("Non-finite states")
    return [out[: len(x.owner)].copy() for x, out in zip(inputs, output, strict=True)], ids.numel()


def partition(work, order, cap=1536):
    """Microbatches based only on the number and width of input windows."""
    chunk = []
    current = 0
    n = 0
    for i in order:
        length, count = work[i]
        if chunk and (n + count) * max(current, length) > cap:
            yield chunk
            current = n = 0
            chunk = []
        chunk.append(i)
        current = max(current, length)
        n += count
    if chunk:
        yield chunk
