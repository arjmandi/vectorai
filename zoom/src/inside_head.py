"""Distill the future location of an answer from the current layers of a frozen reader."""

import torch
from torch import nn
from torch.nn import functional as f

HEADS = ("token", "joint", "flow", "input")
STEPS = (4, 8, 16)


def partition(logits, valid, limit=30):
    """Log Z over complete legal intervals. Inputs exclude the no-answer position."""
    if (
        logits.ndim != 3
        or logits.shape[2] != 2
        or valid.shape != logits.shape[:2]
        or limit < 1
        or valid.dtype != torch.bool
        or not valid.any(1).all()
        or not torch.isfinite(logits[valid]).all()
    ):
        raise ValueError("Check endpoint dimensions")
    x = logits.masked_fill(~valid[:, :, None], -torch.inf)
    # Work in float64 after the student to keep improbable end points numerically visible.
    x = x.to(torch.float64)
    shift = x.amax(1, keepdim=True).detach()
    a, b = (x - shift).exp().unbind(2)
    span = min(limit, x.shape[1])
    # Each window is [i,i+span), including only legal ends.
    tail = f.pad(b, (0, span - 1)).unfold(1, span, 1).sum(-1)
    head = f.pad(a, (span - 1, 0)).unfold(1, span, 1).sum(-1)
    mass = torch.stack((a * tail, b * head), -1)
    total = mass[:, :, 0].sum(1)
    if torch.any(total < 1e-250):
        # Widely separated, incompatible endpoint maxima can otherwise underflow together.
        n = x.shape[1]
        starts = torch.arange(n, device=x.device)
        stop = starts[:, None] + torch.arange(span, device=x.device)
        joint = x[:, :, 0, None] + x[:, stop.clamp(max=n - 1), 1]
        joint = joint.masked_fill(stop[None] >= n, -torch.inf)
        logz = joint.reshape(len(x), -1).logsumexp(1)
        probabilities = (joint - logz[:, None, None]).exp()
        left = probabilities.sum(2)
        right = torch.zeros_like(left).scatter_add(
            1, stop.clamp(max=n - 1).reshape(1, -1).expand(len(x), -1), probabilities.flatten(1)
        )
        return logz, torch.stack((left, right), -1)
    logz = total.log() + shift[:, 0].sum(1)
    return logz, mass / total[:, None, None]


def divergence(student, teacher, valid, temperature=1.6, limit=30):
    s = student / temperature
    t = teacher / temperature
    with torch.no_grad():
        logt, mu = partition(t, valid, limit)
    logs, _ = partition(s, valid, limit)
    return (logs - logt + ((t - s) * mu).sum((1, 2))) * (temperature**2)


def loss(student, teacher, mask, kind):
    if kind not in HEADS:
        raise ValueError("Unknown estimator")
    s, t = student[:, 1:], teacher[:, 1:]
    if mask.shape != t.shape[:2] or s.shape != t.shape:
        raise ValueError("Check the predicted intervals")
    if kind == "token":
        temp = 1.6
        logits = (s / temp).masked_fill(~mask[:, :, None], -1e4)
        delta = (t / temp).masked_fill(~mask[:, :, None], -1e4)
        kl = (
            f.kl_div(logits.log_softmax(1), delta.softmax(1), reduction="none").sum((1, 2))
            * temp**2
        )
    else:
        kl = divergence(s, t, mask)
    absolute = (f.smooth_l1_loss(s, t, reduction="none").mean(-1) * mask).sum(1) / mask.sum(1)
    confidence = f.smooth_l1_loss(student[:, 0], teacher[:, 0], reduction="none").mean(1)
    return (kl + 0.3 * absolute + 0.22 * confidence).mean()


class Forecast(nn.Module):
    def __init__(self, kind, width=64, d=384):
        super().__init__()
        if kind not in HEADS:
            raise ValueError("Unknown estimator")
        self.kind = kind
        self.local = nn.Linear(d, width)
        self.cls = nn.Linear(d, width, bias=False)
        self.project = nn.Linear(width, 2)
        self.direct = nn.Linear(d, 2, bias=False)
        self.features = nn.Linear(2, width, bias=False)
        # Uniform and fixed-prior controls contain the same number of stored coefficients.
        self.coefficient = nn.Parameter(
            torch.full((2,), 0.5 if kind in ("input", "flow") else 0.0),
            requires_grad=kind == "input",
        )
        if kind != "input":
            self.features.weight.data.zero_()
            self.features.weight.requires_grad_(False)
        nn.init.zeros_(self.direct.weight)

    def forward(self, x, prior):
        u = f.layer_norm(x, (x.shape[-1],), eps=1e-5)
        z = self.local(u) + self.cls(u[:, :1])
        if self.kind == "input":
            z = z + self.features(prior / 5.0)
        return self.direct(u) + self.project(f.silu(z)) + self.coefficient * prior
