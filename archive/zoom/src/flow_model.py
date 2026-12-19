"""Bidirectional tokenwise gradient systems and an equal-map local interpolation control."""

import torch
from torch import nn
from torch.nn import functional as F

from .data import CACHE
from .fact_codec import RELATIONS
from .native import extension


class Relax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g, lag):
        if (
            x.dtype != torch.float32
            or g.dtype != torch.float32
            or x.device.type != "cpu"
            or g.device.type != "cpu"
        ):
            raise ValueError("Expected two float32 CPU tensors")
        x = x.contiguous()
        g = g.contiguous()
        raw = extension("flow_scan").solve(x.detach().numpy(), g.detach().numpy(), lag)
        y = torch.from_numpy(raw)
        ctx.lag = lag
        ctx.save_for_backward(x, g, y)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, g, y = ctx.saved_tensors
        raw = extension("flow_scan").adjoint(
            x.detach().numpy(),
            g.detach().numpy(),
            y.detach().numpy(),
            dy.detach().contiguous().numpy(),
            ctx.lag,
        )
        return torch.from_numpy(raw[0]), torch.from_numpy(raw[1]), None


def reference(x, g, lag):
    """Literal torch recurrence for verification and transfer to other devices."""
    layers = []
    for reverse in (0, 1):
        a, b = [t.chunk(2, -1)[reverse] for t in (x, g)]
        if reverse:
            a, b = a.flip(1), b.flip(1)
        tmp = []
        empty = torch.zeros_like(a[:, 0])
        for i in range(a.size(1)):
            if not lag:
                previous = tmp[-1] if i else empty
            else:
                previous = a[:, i - lag] if i >= lag else empty
            tmp.append(b[:, i] * previous + (1 - b[:, i]) * a[:, i])
        out = torch.stack(tmp, 1)
        layers.append(out.flip(1) if reverse else out)
    return torch.cat(layers, -1)


def retain(log_odds, steps):
    if steps == 0:
        return torch.sigmoid(log_odds)
    rate = F.softplus(-log_odds)
    if steps == -1:
        return torch.exp(-rate)
    if steps < 1:
        raise ValueError("Use direct, exponential or positive implicit steps")
    return torch.exp(-steps * torch.log1p(rate / steps))


class Transport(nn.Module):
    def __init__(self, width, lag):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.rates = nn.Linear(width, 2 * width)
        self.mix = nn.Linear(width, width)
        self.dropout = nn.Dropout(0.10)
        self.lag = lag
        with torch.no_grad():
            self.rates.bias[width:] = torch.linspace(-1.0, 2.0, width // 2).repeat(2)

    def forward(self, x, visible, steps=0, slow=False):
        proposal, p = self.rates(self.norm(x)).chunk(2, -1)
        target = proposal * visible
        g = retain(p, steps)
        z = reference(target, g, self.lag) if slow else Relax.apply(target, g, self.lag)
        return x + self.dropout(self.mix(F.gelu(z)))


class Flow(nn.Module):
    def __init__(self, width=96, depth=4, method="flow"):
        super().__init__()
        if method not in ("flow", "local") or width % 2 or width < 2 or not 1 <= depth <= 12:
            raise ValueError("Check writer")
        self.words = nn.Embedding(30522, 384, padding_idx=0)
        self.words.weight.requires_grad_(False)
        self.input = nn.Linear(384, width, bias=False)
        self.flag = nn.Embedding(11, width, padding_idx=0)
        self.position = nn.Embedding(512, width)
        self.out = nn.Linear(width, len(RELATIONS) * 2)
        self.sections = nn.ModuleList(
            Transport(width, 0 if method == "flow" else 2**k) for k in range(depth)
        )
        self.norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(0.12)
        with torch.no_grad():
            self.flag.weight.normal_(0.0, 0.20)
            self.position.weight.normal_(0.0, 0.10)
        self.cache = None

    @torch.no_grad()
    def initial(self):
        from safetensors.torch import load_file

        data = load_file(CACHE / "msmarco" / "model.safetensors")
        raw = data["bert.embeddings.word_embeddings.weight"]
        self.words.weight.copy_(F.layer_norm(raw, (384,)))
        return self

    @torch.no_grad()
    def compile_table(self):
        if self.training:
            raise RuntimeError("Compile only for inference")
        self.cache = self.input(self.words.weight)
        return self

    def train(self, mode=True):
        if mode:
            self.cache = None
        return super().train(mode)

    def encode(self, ids, shape, steps=0, slow=False):
        context = (
            self.input(self.words(ids)) if self.cache is None else F.embedding(ids, self.cache)
        )
        x = self.dropout(context + self.flag(shape) + self.position.weight[: ids.shape[1]])
        valid = (shape != 0).unsqueeze(-1)
        for layer in self.sections:
            x = layer(x, valid, steps, slow)
        return self.norm(x)

    def forward(self, ids, shape, steps=0, slow=False):
        x = self.encode(ids, shape, steps, slow)
        return self.out(self.dropout(x)).view(*ids.shape, len(RELATIONS), 2)
