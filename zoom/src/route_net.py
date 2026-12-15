"""Direct prediction of every internal interval using an unconstrained head on the same encoder."""

import torch
from torch import nn
from torch.nn import functional as F

from .subview_net import DIM, Reader, objective

HIDDEN = 12


def sublists(x):
    """Single prefix scan. The result has an inclusive start and end axis."""
    seq = x.cumsum(1)
    first = torch.cat([torch.zeros_like(seq[:, :1]), seq[:, :-1]], 1)
    return seq.unsqueeze(1) - first.unsqueeze(2)


def cells(x):
    k = x["atom"].shape[1]
    index = torch.arange(k, device=x["count"].device)
    width = index[None, :] - index[:, None] + 1
    active = (width[None, :, :] > 0) & (index[None, None, :] < x["count"][:, None, None])
    return index, width.clamp_min(1), active


class Intervals(Reader):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ends = nn.Linear(DIM, 3 * HIDDEN)
        self.amount = nn.Linear(6, HIDDEN)
        self.value = nn.Linear(HIDDEN, 1)
        self.offset = nn.Linear(DIM, 1)

    def forward(self, x):
        # Capture the original encoder output, including the original padding mask.
        hidden = []
        hook = self.link.register_forward_pre_hook(lambda module, args: hidden.append(args[0]))
        try:
            out = super().forward(x)
        finally:
            hook.remove()
        z = hidden[0]
        size = x["size"].float()
        length = size.sum(1).clamp_min(1)
        pos, width, valid = cells(x)
        count = x["count"].float().clamp_min(1)[:, None, None]
        share = (sublists(size) / length[:, None, None]).clamp(0, 1)
        first, last, mass = self.ends(z).chunk(3, dim=-1)
        step = width[None, :, :] / count
        left = pos[None, :, None] / count
        right = (pos[None, None, :] + 1) / count
        signals = torch.stack(
            [
                step,
                left.expand_as(step),
                right.expand_as(step),
                share,
                share.square(),
                width.log()[None, :, :].expand_as(step) * 0.35,
            ],
            -1,
        )
        summary = sublists(mass) / width[None, :, :, None]
        encoding = first.unsqueeze(2) + last.unsqueeze(1) + summary + self.amount(signals)
        # No derivative target or interval consistency term. Only the known range of each entry.
        raw = self.value(F.silu(encoding)).squeeze(-1)
        raw = raw + (sublists(self.offset(z).squeeze(-1)) / width[None, :, :]) - 1.2
        out["curve"] = (2 * share * torch.sigmoid(raw)).clamp(max=1.0) * valid
        return out


def gold(x):
    length = x["size"].sum(1) + x["target"]
    target = x["h"].float()[:, None, :] - x["d"].float().flip(1).cumsum(1).flip(1)
    return torch.triu(target).cumsum(-1) * 2 / length.clamp_min(1)[:, None, None]


def loss(scores, x):
    base, _ = objective(scores, x, False)
    pred = scores["curve"]
    _, width, keep = cells(x)
    difference = (pred - gold(x)) * keep
    shape = (len(keep), keep.shape[1])
    ids = (width - 1).flatten().expand(len(pred), -1)
    level = difference.new_zeros(shape).scatter_add(1, ids, difference.flatten(1))
    divisor = (x["count"][:, None] - torch.arange(shape[1], device=pred.device)).clamp_min(1)
    centered = difference - ((level / divisor).gather(1, ids).reshape_as(pred) * keep)
    per = (difference.square() + 2 * centered.square()).sum((1, 2)) / keep.sum((1, 2)).clamp_min(1)
    weights = x["widths"].float().reciprocal()
    value = (per * weights[x["group"]]).sum() / len(weights)
    return base + 0.6 * value, value.detach()
