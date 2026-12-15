"""Learn at natural quotation boundaries. One underlying encoder for all comparisons."""

import torch
from torch import nn
from torch.nn import functional as F

from .subview_net import DIM, Reader, objective

SLOTS = 16
FITS = ("whole", "paths", "direct", "sets")


class Field(Reader):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rates = nn.Linear(DIM, SLOTS)
        self.shares = nn.Linear(DIM, SLOTS)

    def forward(self, x):
        captured = []
        hook = self.link.register_forward_pre_hook(lambda module, args: captured.append(args[0]))
        try:
            out = super().forward(x)
        finally:
            hook.remove()
        z = captured[0]
        size = x["size"].float()
        mass = size / size.sum(1, keepdim=True).clamp_min(1)
        pooled = (mass.unsqueeze(-1) * z).sum(1)
        out["rates"] = (2 * mass.unsqueeze(-1)) * F.softplus(self.rates(z) - 1.6)
        out["shares"] = self.shares(pooled).softmax(-1)
        return out


def masks(x):
    bit = 1 << torch.arange(x["size"].shape[1], device=x["sets"].device)
    return (x["sets"].unsqueeze(2).long().bitwise_and(bit) > 0).float()


def saturated(rates, shares, visible):
    """Positive mixtures. An offer can saturate at different rates on each axis."""
    intensity = torch.bmm(visible, rates)
    return (-torch.expm1(-intensity) * shares[:, None, :]).sum(-1)


def captured(h, d, visible):
    """First-hit mass of each binary mask. Propagate survival in source order."""
    follow = d / h.unsqueeze(2).clamp_min(1.0e-30)
    pending = h - d.sum(1)
    survive = []
    total = visible.new_zeros(visible.shape[:2])
    for j in range(h.shape[1]):
        mass = pending[:, j, None]
        if j:
            source = torch.stack(survive, 2)
            mass = mass + torch.bmm(source, follow[:, :j, j : j + 1]).squeeze(-1)
        shown = visible[:, :, j]
        total = total + mass * shown
        survive.append(mass * (1 - shown))
    return total


def loss(out, x, fit):
    if fit not in FITS:
        raise ValueError("Check supervision")
    base, prior = objective(out, x, fit == "paths")
    if fit in ("whole", "paths"):
        return base, prior
    visible = masks(x)
    size = x["size"].float()
    length = size.sum(-1, keepdim=True)
    truth = 2 * x["credit"].float() / (length + x["target"][:, None]).clamp_min(1)
    if fit == "direct":
        pred = saturated(out["rates"], out["shares"], visible)
        full = (-torch.expm1(-out["rates"].sum(1)) * out["shares"]).sum(-1)
    else:
        pred = captured(out["h"], out["d"], visible)
        full = out["balanced"]
    # Partial credit as well as departures from a simple length interpolation.
    share = (visible * size[:, None, :]).sum(2) / length.clamp_min(1)
    last = full - x["grade"].float()
    delta = pred - truth
    residual = delta - share * last[:, None]
    penalty = 0.25 * last.square() + (delta.square() + 2 * residual.square()).mean(1)
    w = x["widths"].float().reciprocal()
    value = (w[x["group"]] * penalty).sum() / len(w)
    return base + 0.6 * value, value.detach()
