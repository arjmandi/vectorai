"""Joint reader with immutable lower layers and separately trained stopping points."""

from copy import deepcopy

import torch
from torch import nn

from .absence_field import nll
from .data import CACHE
from .fact_model import D, Writer
from .flow_model import Transport

HALTS = ("early_linear", "early_flow", "mid_linear", "mid_flow", "ends", "many")


def run(blocks, x, valid):
    mask = valid[:, None, None, :]
    for layer in blocks:
        x = layer(x, mask)
    return x


class Adapter(nn.Module):
    def __init__(self, width=64, depth=4):
        super().__init__()
        self.norm = nn.LayerNorm(D)
        self.down = nn.Linear(D, width)
        self.law = nn.ModuleList(Transport(width, 0) for _ in range(depth))
        self.base = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2))

    def forward(self, x, valid, steps=0):
        z = self.down(self.norm(x))
        for law in self.law:
            z = law(z, valid[..., None], steps)
        return self.base(z)


class Last(nn.Module):
    def __init__(self, blocks):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.out = nn.Linear(D, 2)

    def forward(self, x, valid):
        return self.out(run(self.blocks, x, valid))


class Deep(nn.Module):
    """The first eight of the twelve MiniLM layers are frozen and shared."""

    def __init__(self):
        super().__init__()
        self.basis = Writer(depth=12)
        top = self.basis.blocks[8:]
        self.basis.blocks = self.basis.blocks[:8]
        self.basis.out = nn.Identity()
        self.heads = nn.ModuleDict(
            dict(
                early_linear=nn.Linear(D, 2),
                early_flow=Adapter(),
                mid_linear=nn.Linear(D, 2),
                mid_flow=Adapter(),
                ends=Last(top),
                many=Last(deepcopy(top)),
            )
        )
        self.basis.requires_grad_(False).eval()

    @torch.no_grad()
    def initial(self):
        from safetensors.torch import load_file

        self.basis.initial("reader")
        data = load_file(CACHE / "reader" / "model.safetensors")
        for branch in ("ends", "many"):
            head = self.heads[branch]
            for i, block in enumerate(head.blocks, 8):
                block.initial(data, f"bert.encoder.layer.{i}.")
            for key in ("weight", "bias"):
                getattr(head.out, key).copy_(data["qa_outputs." + key])
        return self

    def train(self, mode=True):
        super().train(mode)
        self.basis.eval()
        return self

    def start(self, ids, shape):
        w = self.basis
        x = w.words(ids) + w.segment((shape > 1).long()) + w.positions.weight[: ids.shape[1]]
        return run(w.blocks[:4], w.norm(x), shape != 0)

    def middle(self, x, visible):
        return run(self.basis.blocks[4:], x, visible)

    def answer(self, name, x, visible, steps=0):
        h = self.heads[name]
        if name.endswith("_linear"):
            return h(x)
        if name.endswith("_flow"):
            return h(x, visible, steps)
        return h(x, visible)

    def forward(self, ids, shape):
        with torch.no_grad():
            visible = shape != 0
            x = self.start(ids, shape)
            y = self.middle(x, visible)
        return {k: self.answer(k, x if k.startswith("early") else y, visible) for k in HALTS}

    def losses(self, ids, shape, valid, mark):
        fields = self(ids, shape)
        return {
            k: nll(v, valid, mark, "ends" if k == "ends" else "many") for k, v in fields.items()
        }
