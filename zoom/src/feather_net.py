"""A small word-level reader with learned positive coefficients on a path."""

import torch
from torch import nn
from torch.nn import functional as F

from .feather_torch import Equilibrium, update

MODES = ("equilibrium", "step")
GROUPS = 4
WIDTH = 48
SCALES = (1.0, 9.0, 64.0, 512.0)


def transport(x, a, valid, scale, mode):
    """The last token has zero conductance towards the first padding position."""
    n, t, d = x.shape
    mass, edge = a.chunk(2, -1)
    m = 0.1 + F.softplus(mass)
    c = scale * torch.sigmoid(edge) * F.pad(valid[:, 1:], (0, 1)).unsqueeze(-1)
    u = x.reshape(n, t, GROUPS, d // GROUPS)
    if mode == "equilibrium":
        z = Equilibrium.apply(m, c, u)
    elif mode == "step":
        z = update(m, c, u)
    else:
        raise ValueError("Unknown update")
    return z.reshape(n, t, d)


class Refine(nn.Module):
    def __init__(self):
        super().__init__()
        self.lookup = nn.Linear(384, WIDTH)
        self.question = nn.Linear(384, WIDTH)
        self.keys = nn.Linear(96 + 64, WIDTH)
        self.context = nn.Linear(96 + 64 + 40, WIDTH)
        self.focus = nn.Parameter(torch.tensor([9.0, 0.0, 0.5]))
        self.update = nn.Linear(5 * WIDTH + 6, WIDTH)
        self.norm = nn.LayerNorm(WIDTH)
        self.coefficients = nn.Linear(WIDTH, 2 * GROUPS)
        self.mix = nn.Linear(3 * WIDTH, WIDTH)
        self.boundaries = nn.Conv1d(WIDTH, WIDTH, 3, padding=1)
        self.finish = nn.Linear(WIDTH, 40)
        self.drop = nn.Dropout(0.10)
        self.register_buffer("scales", torch.tensor(SCALES))
        nn.init.normal_(self.finish.weight, std=0.009)
        nn.init.zeros_(self.finish.bias)

    def forward(self, h, q, mask, d, valid, sim, gate, same, old, mode):
        # Revisit an aligned question word in light of its best passage sites.
        doc = torch.cat((d[:, :, :96], d[:, :, 96:] * 8.0), dim=-1)
        ctx = self.drop(doc)
        v = F.layer_norm(self.context(torch.cat([ctx, h], dim=-1)), (WIDTH,))
        z = self.drop(q)
        keys = self.lookup(z)
        scores = (self.keys(ctx) @ keys.transpose(1, 2)) / (WIDTH**0.5)
        scores = scores + self.focus[0] * sim + self.focus[1] * same + self.focus[2] * old
        scores = scores.masked_fill(~mask[:, None, :], -1.0e4)
        along = scores.softmax(2)
        across = scores.masked_fill(~valid[:, :, None], -1.0e4).softmax(1) * mask[:, None, :]
        ask = along @ self.question(z)
        partner = along @ (across.transpose(1, 2) @ v)
        a = torch.stack(
            (
                scores.amax(2),
                along.amax(2),
                across.amax(2),
                (across * gate[:, None, :]).sum(2),
                (along * same).sum(2),
                (along * sim).sum(2),
            ),
            dim=-1,
        )
        combined = torch.cat([v, ask, v * ask, partner, v * partner, a], dim=-1)
        x = self.norm(v + F.gelu(self.update(self.drop(combined))))
        z = transport(x, self.coefficients(x), valid, self.scales, mode)
        local = F.gelu(self.mix(self.drop(torch.cat([x, z, z * x], -1))))
        a = self.drop(local) * valid[:, :, None]
        edges = F.gelu(self.boundaries(a.transpose(1, 2)).transpose(1, 2))
        return h + self.finish(self.drop(local + edges))


class Reader(nn.Module):
    """Document input already contains the two frozen quantized projections."""

    def __init__(self, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError("Different implicit layer")
        self.mode = mode
        self.question = nn.Linear(384, 64)
        self.focus = nn.Linear(384, 32)
        self.request = nn.Linear(3 * 384, 32)
        self.mix = nn.Linear(100, 40)
        self.steps = nn.ModuleList(
            nn.Conv1d(40, 40, 5, dilation=d, padding=2 * d) for d in (1, 2, 4, 8)
        )
        self.output = nn.Linear(40, 3)
        self.drop = nn.Dropout(0.1)
        self.refine = Refine()

    def initialize(self, state):
        weights = {k: v for k, v in state.items() if not k.startswith("doc.")}
        missing, extra = self.load_state_dict(weights, strict=False)
        if extra or set(missing) != {"refine." + k for k in self.refine.state_dict()}:
            raise ValueError("Initial locator weights do not match")

    def forward(self, q, word, mask, ref, d, name, valid, query_code, gate, initial=False):
        q = F.layer_norm(q, (384,))
        mean = (q * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)
        request = self.request(torch.cat([q[:, 0], mean, F.layer_norm(ref, (384,))], dim=-1))
        keys = self.question(self.drop(q))
        values = self.focus(q)
        raw, local = d[:, :, :64], d[:, :, 64:96]
        if self.training:
            local = local + 0.008 * torch.randn_like(local)
        old = (raw @ keys.transpose(1, 2)) * 0.125
        same = (name[:, :, None] == word[:, None, :]) & mask[:, None, :]
        affinity = old.masked_fill(~mask[:, None, :], -1.0e4)
        weight = affinity.softmax(2)
        match = weight @ values
        extra = torch.stack(
            (affinity.amax(2), weight.amax(2), same.float().sum(2), (weight * same).sum(2)), dim=-1
        )
        h = F.gelu(
            self.mix(torch.cat([local, local * request[:, None], local * match, extra], dim=-1))
        )
        for conv in self.steps:
            a = self.drop(h) * valid[:, :, None]
            h = h + 0.5 * F.gelu(conv(a.transpose(1, 2)).transpose(1, 2))
        if not initial:
            sim = d[:, :, 96:] @ query_code.transpose(1, 2)
            h = self.refine(h, q, mask, d, valid, sim, gate, same, old, self.mode)
        return self.output(h).masked_fill(~valid[:, :, None], -1.0e4)
