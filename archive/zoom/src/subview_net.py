"""A common network for scoring full offers and predicting their internal credit flow."""

import math

import torch
from torch import nn
from torch.nn import functional as F

DIM = 48
ATTN = 16
LIMIT = 28
READOUT = ("pooled", "directional", "balanced")


def reconcile(h, forward, backward):
    """Both arcs are oriented from earlier to later. Bounds survive taking the minimum."""
    links = torch.minimum(forward, backward)
    score = h.sum(-1) - links.sum((-1, -2))
    scale = score.clamp_min(1)
    return score / scale, h / scale[:, None], links / scale[:, None, None]


def distribution(z, right, left, terminal, size):
    """Triangular transport. The extra class is termination for a row and birth for a column."""
    # Inputs are (candidate, group, group) and (candidate, group).
    credit = 2 * size / size.sum(1, keepdim=True).clamp_min(1)
    h = credit * z.sigmoid()
    k = z.shape[1]
    enabled = size > 0
    pair = enabled.unsqueeze(2) & enabled.unsqueeze(1)
    active = torch.triu(pair, diagonal=1)
    q = right.masked_fill(~active, -1e4)
    r = left.masked_fill(~active, -1e4).transpose(1, 2)
    a = F.log_softmax(torch.cat([q, terminal[:, :, 0:1]], -1), -1)
    b = F.log_softmax(torch.cat([r, terminal[:, :, 1:2]], -1), -1)
    f = h.unsqueeze(-1) * a[:, :, :k].exp()
    g = (h.unsqueeze(-1) * b[:, :, :k].exp()).transpose(1, 2)
    direct = (0.5 * h * (a[:, :, -1].exp() + b[:, :, -1].exp())).sum(1).clamp_max(1)
    value, mass, d = reconcile(h, f, g)
    return dict(
        balanced=value,
        directional=direct,
        h=mass,
        d=d,
        own=z,
        capacity=credit,
        row=a,
        col=b,
        gross=h,
        disagreement=(f - g).abs().sum((1, 2)),
    )


def normalized(x, mu, sd):
    return ((x.float() - mu) / sd).clamp(-6, 6)


class Reader(nn.Module):
    """Two-way local and full interactions. Outputs share exactly the same observations."""

    def __init__(self, blocks=159, views=237):
        super().__init__()
        for kind, n in (("unit", blocks), ("view", views)):
            self.register_buffer(kind + "_mean", torch.zeros(n))
            self.register_buffer(kind + "_sd", torch.ones(n))
        self.view = nn.Sequential(
            nn.Linear(views, DIM), nn.SiLU(), nn.Dropout(0.10), nn.Linear(DIM, DIM)
        )
        self.atom = nn.Sequential(
            nn.Linear(blocks, DIM), nn.SiLU(), nn.Dropout(0.075), nn.Linear(DIM, DIM)
        )
        self.local = nn.Sequential(nn.Linear(4 * DIM, DIM), nn.SiLU(), nn.Linear(DIM, DIM))
        self.pre = nn.LayerNorm(DIM)
        self.message = nn.Linear(DIM, 2 * ATTN + DIM)
        self.weight = nn.Embedding(2 * LIMIT - 1, 3)
        nn.init.zeros_(self.weight.weight)
        self.match = nn.Parameter(torch.tensor([0.3, 0.55, 0.55]))
        self.adjust = nn.Sequential(
            nn.Linear(DIM * 2, DIM), nn.SiLU(), nn.Dropout(0.075), nn.Linear(DIM, DIM)
        )
        self.scorer = nn.Sequential(nn.Linear(2 * DIM, 32), nn.SiLU(), nn.Linear(32, 1))
        self.after = nn.LayerNorm(DIM)
        self.link = nn.Linear(DIM, 4 * ATTN + 3)
        self.register_buffer("pos", torch.arange(LIMIT))

    def forward(self, x):
        unit = normalized(x["atom"], self.unit_mean, self.unit_sd)
        pooled = normalized(x["whole"], self.view_mean, self.view_sd)
        size = x["size"].float()
        k = size.shape[1]
        where = self.pos[:k]
        valid = where[None, :] < x["count"][:, None]
        visible = valid[:, :, None].float()
        common = self.view(pooled)
        local = self.atom(unit) * visible
        prev = F.pad(local[:, :-1], (0, 0, 1, 0))
        after = F.pad(local[:, 1:], (0, 0, 0, 1))
        ctx = torch.cat([prev, local, after, common[:, None, :].expand(-1, k, -1)], 2)
        source = self.pre(local + self.local(ctx)) * visible
        q, a, v = self.message(source).split([ATTN, ATTN, DIM], -1)
        offset = where[None, :] - where[:, None]
        distance = self.weight(offset + LIMIT - 1)
        overlap = x["pairs"].float()
        repeat = (overlap + overlap.transpose(1, 2)).log1p()

        def affinity(i, j, col):
            return (
                torch.bmm(i, j.transpose(1, 2)) / math.sqrt(ATTN)
                + distance[:, :, col]
                + self.match[col] * repeat
            )

        logits = affinity(q, a, 0)
        weights = torch.softmax(logits.masked_fill(~valid[:, None, :], -1e4), -1)
        combine = torch.bmm(weights, v)
        features = self.after(source + self.adjust(torch.cat([source, combine], -1))) * visible
        summary = features.sum(1) / visible.sum(1).clamp_min(1)
        direct = self.scorer(torch.cat([common, summary], -1)).squeeze(-1)
        key = self.link(features)
        l1, r1, l2, r2 = key[:, :, : 4 * ATTN].chunk(4, dim=-1)
        start = affinity(l1, r1, 1)
        finish = affinity(l2, r2, 2)
        out = distribution(key[:, :, -3] - 1.15, start, finish, key[:, :, -2:] + 2, size)
        out["pooled"] = torch.sigmoid(direct - 0.82) * (size.sum(1) > 0)
        return out


def supervision(out, x):
    """Endpoint/path cross entropy with the common full-offer denominator."""
    size = x["size"].float()
    den = (size.sum(1) + x["target"]).clamp_min(1)
    h = x["h"].float() * (2 / den)[:, None]
    d = x["d"].float() * (2 / den)[:, None, None]
    z = out["own"]
    # Bernoulli event with total mass equal to the maximum possible share.
    own = out["capacity"] * F.softplus(z) - h * z

    def side(p, a):
        stop = (h - a.sum(2)).clamp_min(0)
        return -((p[:, :, :-1] * a).sum(2) + p[:, :, -1] * stop)

    row = side(out["row"], d)
    col = side(out["col"], d.transpose(1, 2))
    # Interval loss penalizes a systematic bias that cancels on the full offer.
    delta = out["h"] - h
    arc = out["d"] - d
    marginal = delta[:, None, :] - arc.flip(1).cumsum(1).flip(1)
    err = torch.triu(marginal).cumsum(-1)
    n = x["count"][:, None]
    alive = torch.arange(h.shape[-1], device=h.device) < n
    active = torch.triu(alive[:, None, :] & alive[:, :, None])
    norm = active.sum((1, 2)).clamp_min(1)
    risk = (err.square() * active).sum((1, 2)) / norm
    return (own + 0.5 * (row + col)).sum(1), risk


def objective(out, x, extra):
    """Average over article-level groups. Centering emphasizes decisions inside the graph."""
    width = x["widths"]
    group = x["group"]
    weight = width.float().reciprocal()
    y = x["grade"].float()
    residual = torch.stack([out[k] - y for k in READOUT], 1)
    mean = residual.new_zeros((len(width), 3)).index_add(0, group, residual) * weight[:, None]
    centered = residual - mean[group]
    loss = (residual.square() + 4 * centered.square()).mean(1)
    base = loss
    if extra:
        nll, risk = supervision(out, x)
        loss = loss + 0.006 * nll + 0.25 * risk
    return (weight[group] * loss).sum() / len(width), base.detach().mean()
