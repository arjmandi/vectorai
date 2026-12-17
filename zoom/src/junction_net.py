"""Give the attention table a role in the energy of the quotation reader."""

import torch
from torch import nn
from torch.nn import functional as F

from .feather_net import GROUPS, WIDTH, Reader, Refine
from .junction import Coupled, exchange

MODES = ("coupled", "exchange")


def match(scores, mask, valid):
    """The two directional distributions and a common nonnegative edge factor."""
    allowed = valid[:, :, None] & mask[:, None, :]
    rows = scores.masked_fill(~mask[:, None, :], -1.0e4)
    cols = rows.masked_fill(~valid[:, :, None], -1.0e4)
    along = rows.log_softmax(2)
    across = cols.log_softmax(1)
    h = (0.5 * (along + across)).exp() * allowed
    return rows, along.exp(), across.exp() * mask[:, None, :], h


class Relations(Refine):
    def __init__(self):
        super().__init__()
        self.links = nn.Linear(WIDTH, GROUPS)
        self.anchors = nn.Linear(WIDTH, GROUPS)
        self.register_buffer("maximum", torch.tensor([1.0, 2.0, 4.0, 8.0]))

    def geometry(self, x, question, affinity, valid):
        mass, edge = self.coefficients(x).chunk(2, -1)
        m = 0.1 + F.softplus(mass)
        c = self.scales * torch.sigmoid(edge) * F.pad(valid[:, 1:], (0, 1)).unsqueeze(-1)
        n = 0.1 + F.softplus(self.anchors(question))
        h = (self.maximum * self.links(x).sigmoid())[..., None] * affinity.unsqueeze(2)
        u = x.unflatten(2, (GROUPS, -1))
        v = question.unflatten(2, (GROUPS, -1))
        return m, c, u, n, v, h

    def before(self, h, q, mask, d, valid, sim, gate, same, old):
        doc = torch.cat((d[:, :, :96], d[:, :, 96:] * 8.0), dim=-1)
        ctx = self.drop(doc)
        v = F.layer_norm(self.context(torch.cat([ctx, h], dim=-1)), (WIDTH,))
        z = self.drop(q)
        keys = self.lookup(z)
        scores = (self.keys(ctx) @ keys.transpose(1, 2)) / (WIDTH**0.5)
        scores = scores + self.focus[0] * sim + self.focus[1] * same + self.focus[2] * old
        scores, along, across, affinity = match(scores, mask, valid)
        question = self.question(z)
        ask = along @ question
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
        return self.geometry(x, F.layer_norm(question, (WIDTH,)), affinity, valid)

    def after(self, h, x, z, valid):
        x, z = x.flatten(2), z.flatten(2)
        local = F.gelu(self.mix(self.drop(torch.cat([x, z, z * x], -1))))
        a = self.drop(local) * valid[:, :, None]
        edges = F.gelu(self.boundaries(a.transpose(1, 2)).transpose(1, 2))
        return h + self.finish(self.drop(local + edges))

    def forward(self, h, q, mask, d, valid, sim, gate, same, old, mode):
        eq = self.before(h, q, mask, d, valid, sim, gate, same, old)
        if mode == "coupled":
            z, _ = Coupled.apply(*eq)
        elif mode == "exchange":
            z, _ = exchange(*eq)
        else:
            raise ValueError("Unregistered model")
        return self.after(h, eq[2], z, valid)


class Joint(Reader):
    def __init__(self, mode):
        if mode not in MODES:
            raise ValueError("Unregistered model")
        super().__init__("equilibrium")
        self.mode = mode
        # Keep identical initial tensors on every parameter inherited from the path model.
        original = self.refine.state_dict()
        self.refine = Relations()
        self.refine.load_state_dict(original, strict=False)
