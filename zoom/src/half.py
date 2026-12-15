"""Same six blocks, with either hard supervision or full distribution transfer."""

import math

import torch
from torch import nn

from .absence_field import Sum, nll
from .absence_model import run
from .data import CACHE
from .fact_model import D, Writer
from .native import extension

BLOCKS = (0, 2, 4, 6, 9, 11)
NAMES = ("plain_ends", "plain_many", "taught_ends", "taught_many")
T = 1.5


def endpoints(delta, valid):
    mask = valid.clone()
    mask[:, 0] = True
    logits = delta.masked_fill(~mask[:, :, None], -torch.inf)
    return torch.logsumexp(logits, dim=1).sum(dim=1), torch.softmax(logits, dim=1)


@torch.no_grad()
def moments(delta, valid, objective):
    """Log normalizer and first moments of the teacher distribution."""
    if objective == "many":
        z, grad = extension("absence_scan").normalizer(
            delta.contiguous().numpy(), valid.contiguous().numpy(), True
        )
        return torch.from_numpy(z).float(), torch.from_numpy(grad)
    if objective == "ends":
        return endpoints(delta, valid)
    raise ValueError("Check objective")


def divergence(student, teacher, valid, objective, temperature=T):
    """Full KL(teacher || student) in O(n). Values can round a few ulps below zero."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Check temperature")
    if (
        student.shape != teacher.shape
        or student.ndim != 3
        or valid.shape != student.shape[:2]
        or student.shape[-1] != 2
        or valid.dtype != torch.bool
        or not valid.shape[1]
        or valid[:, 0].any()
    ):
        raise ValueError("Expected matched endpoint arrays with a separate null at slot 0")
    s = (student - student[:, :1]) / temperature
    with torch.no_grad():
        t = (teacher - teacher[:, :1]) / temperature
        log_t, mu = moments(t, valid, objective)
    log_s = Sum.apply(s, valid, True) if objective == "many" else endpoints(s, valid)[0]
    return (log_s - log_t) + ((t - s) * mu).sum((1, 2))


def loss(name, out, valid, mark, teacher=None):
    if name not in NAMES or name.startswith("taught") != (teacher is not None):
        raise ValueError("Incompatible supervision")
    objective = name.split("_")[1]
    hard = nll(out, valid, mark, objective)
    if teacher is None:
        return hard, hard.detach(), None
    kd = divergence(out, teacher, valid, objective)
    return 0.30 * hard + (0.70 * T**2) * kd, hard.detach(), kd.detach()


class Half(Writer):
    def __init__(self):
        super().__init__(depth=len(BLOCKS))
        del self.case
        self.out = nn.Linear(D, 2)

    @torch.no_grad()
    def initial(self, base="reader"):
        from safetensors.torch import load_file

        data = load_file(CACHE / base / "model.safetensors")
        for table, tag in [
            (self.words, "word"),
            (self.positions, "position"),
            (self.segment, "token_type"),
        ]:
            table.weight.copy_(data[f"bert.embeddings.{tag}_embeddings.weight"])
        for attr in ("weight", "bias"):
            getattr(self.norm, attr).copy_(data["bert.embeddings.LayerNorm." + attr])
            getattr(self.out, attr).copy_(data["qa_outputs." + attr])
        for block, i in zip(self.blocks, BLOCKS, strict=True):
            block.initial(data, f"bert.encoder.layer.{i}.")
        return self

    def embed(self, ids, shape):
        x = (
            self.words(ids)
            + self.segment((shape > 1).long())
            + self.positions.weight[: ids.size(1)]
        )
        return self.dropout(self.norm(x))

    def encode(self, ids, shape):
        return run(self.blocks, self.embed(ids, shape), shape != 0)

    def forward(self, ids, shape):
        return self.out(self.encode(ids, shape))
