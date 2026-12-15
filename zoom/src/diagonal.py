"""Compute only span fields that can influence the external answer rule.

The model is frozen. All implementations have the same valid support.
This module works on tensors. Input loading and verification live in experiments.
"""

from dataclasses import dataclass
from functools import cached_property

import torch
import torch.nn.functional as F

from .native import extension


@dataclass(frozen=True)
class Strip:
    """A two-row halo and a four-diagonal halo around start / length coordinates."""

    n: int
    size: int
    gap: int

    def __post_init__(self):
        if not (1 <= self.n <= self.size and self.gap >= 0):
            raise ValueError("Invalid extent")

    @property
    def w(self):
        return min(self.n, self.gap + 1)

    @property
    def width(self):
        return self.w + 8

    @cached_property
    def rows(self):
        return torch.arange(-2, self.n + 2)[:, None]

    @cached_property
    def offsets(self):
        return torch.arange(-4, self.w + 4)

    @cached_property
    def columns(self):
        return self.rows + self.offsets

    @cached_property
    def domain(self):
        i, j = self.rows, self.columns
        return (i >= 0) & (i < self.size) & (j >= 0) & (j < self.size)

    @cached_property
    def triangle(self):
        i, j = self.rows, self.columns
        return (i >= 0) & (i < self.n) & (j >= i) & (j < self.n) & (self.offsets < self.w)

    @cached_property
    def addresses(self):
        i, d = self.triangle[2:-2, 4:-4].nonzero(as_tuple=True)
        return i, d

    @cached_property
    def patches(self):
        i, d = self.addresses
        dx = torch.arange(-2, 3)
        delta = (dx[:, None] * (self.width - 1) + dx).reshape(1, 25)
        return ((i + 2) * self.width + d + 4)[:, None] + delta

    def gather(self, u, v, p):
        # Only the halo can read padded context. Padding belongs inside the projected model.
        i = self.rows.squeeze(1).clamp(0, self.size - 1)
        j = self.columns.flatten().clamp(0, self.size - 1)
        out = u.index_select(0, i)[:, None] + v.index_select(0, j).view(*self.columns.shape, -1)
        return out + p.index_select(0, self.offsets.abs().clamp_max(len(p) - 1))

    def scores(self, valid):
        i, d = self.addresses
        out = valid.new_full((self.n, self.n), -torch.inf)
        out[i, i + d] = valid.view(-1)
        return out


def layers(model):
    m = model.boundary_representation.boundary_aggregation
    z = model.span_representation
    return (
        (m.span_enum_s, m.span_interaction_s.conv, m.span_scoring_s.mlp_scoring),
        (m.span_enum_e, m.span_interaction_e.conv, m.span_scoring_e.mlp_scoring),
        (z.span_enum, z.span_interaction.conv, model.span_scoring.mlp_scoring),
    )


def composition(conv, score):
    """Fold the first affine scoring map into the spatial correlation, in double."""
    m = score.linear1
    w = m.weight.double()
    c = conv.weight.double().permute(2, 3, 0, 1)
    return (w @ c).flatten(0, 1), w @ conv.bias.double() + m.bias.double()


def score_bound(enumerate_layer, conv, score):
    """Bound even invalid unmasked logits uniformly over finite input vectors, in real arithmetic."""
    kernel, base = composition(conv, score)
    norm = enumerate_layer.layer_norm
    h = len(norm.weight)
    coeff = kernel * norm.weight.double()
    coeff = coeff - coeff.mean(-1, keepdim=True)
    shift = (kernel @ norm.bias.double()).abs()
    high = (h**0.5 * coeff.norm(dim=-1) + shift).sum(0) + base.abs()
    return float(
        (score.linear2.weight.double().abs() @ high + score.linear2.bias.double().abs()).item()
    )


class Conv:
    """Any of four evaluations of a single learned filter on a diagonal band."""

    def __init__(self, layer, gap, method):
        enum, conv, score = layer
        self.enum = enum
        self.score = score
        self.method = method
        self.gap = gap
        if gap < 0:
            raise ValueError("Invalid span gap")
        if tuple(conv.kernel_size) != (5, 5) or conv.groups != 1:
            raise ValueError("Only ordinary five by five filters are supported")
        K, base = composition(conv, score)
        self.model = model = enum.pos_embedding.weight
        self.base = base.to(model)
        h = model.shape[1]
        q = len(base)
        norm = enum.layer_norm
        if method == "factor":
            if model.dtype != torch.float32 or model.device.type != "cpu":
                raise ValueError("The factored kernel requires CPU float32")
            self.fn = extension("diagonal").field
            self.shift = (K @ norm.bias.double()).to(model).contiguous()
            A = K * norm.weight.double()
            self.map = (A - A.mean(2, keepdim=True)).reshape(25 * q, h).to(model)
            dp = torch.arange(-4, gap + 5).abs().clamp_max(len(model) - 1)
            self.pos = self.project(model[dp])
        elif method == "shear":
            # 5x5 becomes 5x9. A stencil tap (u,v) is placed at (u,v-u).
            table = model.new_zeros(q, h, 5, 9)
            for u in range(5):
                for v in range(5):
                    table[:, :, u, v + 4 - u] = K[u * 5 + v]
            self.table = table.contiguous(memory_format=torch.channels_last)
        elif method == "gather":
            self.table = K.permute(1, 0, 2).reshape(q, 25 * h).contiguous().to(model)
        elif method == "tile":
            self.table = (
                K.permute(1, 2, 0)
                .reshape(q, h, 5, 5)
                .to(model)
                .contiguous(memory_format=torch.channels_last)
            )
        else:
            raise ValueError("Unknown algorithm")

    def project(self, f):
        return F.linear(f, self.map).reshape(len(f), 25, -1).transpose(0, 1).contiguous()

    def factored(self, band, s, e, raw, active):
        _, _, scale = torch.native_layer_norm(
            raw, [raw.shape[-1]], None, None, self.enum.layer_norm.eps
        )
        scale = scale.squeeze(-1).masked_fill(~active, 0.0).contiguous()
        values = torch.from_numpy(
            self.fn(
                self.project(s).numpy(),
                self.project(e).numpy(),
                self.pos.numpy(),
                self.shift.numpy(),
                self.base.numpy(),
                scale.numpy(),
            )
        )
        return values[band.addresses]

    def tiled(self, band, s, e, last):
        # Ordinary dense CNN on short rows of the band. Keep the four extra rows/columns.
        b = max(1, round((4 * band.w) ** 0.5))
        nrow = (band.n + b - 1) // b
        top = (torch.arange(nrow) * b)[:, None]
        i = top + torch.arange(-2, b + 2)
        j = top + torch.arange(-2, b + band.w + 1)
        rr = i[:, :, None]
        cc = j[:, None, :]
        delta = cc - rr
        if last:
            valid = (rr >= 0) & (cc < band.n) & (delta >= 0) & (delta < band.w)
        else:
            valid = (rr >= 0) & (rr < band.size) & (cc >= 0) & (cc < band.size)
        a = s[i.clamp(0, band.size - 1)][:, :, None]
        z = e[j.clamp(0, band.size - 1)][:, None, :]
        p = self.model[(j[0, None, :] - i[0, :, None]).abs().clamp_max(len(self.model) - 1)]
        m = self.enum.layer_norm(a + z + p).masked_fill(~valid[:, :, :, None], 0)
        vals = F.conv2d(m.permute(0, 3, 1, 2), self.table, self.base)
        r, d = band.addresses
        return vals.permute(0, 2, 3, 1)[r // b, r % b, r % b + d]

    def gathered(self, band, inputs):
        x = inputs.flatten(0, 1)
        return torch.cat(
            [
                F.linear(x.index_select(0, p.flatten()).reshape(len(p), -1), self.table, self.base)
                for p in band.patches.split(1024)
            ]
        )

    def __call__(self, band, u, v, last=False):
        if band.gap != self.gap or band.size != len(u) or u.shape != v.shape:
            raise ValueError("Incompatible band")
        # Both published sources use the *same* projection at both ends.
        s, e = self.enum.s_mapping(u), self.enum.s_mapping(v)
        if self.method == "tile":
            y = self.tiled(band, s, e, last)
        else:
            raw = band.gather(s, e, self.model)
            keep = band.triangle if last else band.domain
            if self.method == "factor":
                y = self.factored(band, s, e, raw, keep)
            else:
                x = self.enum.layer_norm(raw).masked_fill(~keep.unsqueeze(-1), 0)
                if self.method == "gather":
                    y = self.gathered(band, x)
                else:
                    y = F.conv2d(x.permute(2, 0, 1)[None], self.table, self.base)
                    y = y[0].permute(1, 2, 0)[band.addresses]
        return band.scores(self.score.linear2(y.relu()))


class Head:
    """Boundary attention needs only valid rows and columns. Keep CLS scoring identical."""

    def __init__(self, model, gap, method):
        self.model = model
        self.gap = gap
        self.stages = [Conv(t, gap, method) for t in layers(model)]

    def __call__(self, cls, ctx, size):
        n = len(ctx)
        band = Strip(n, size, self.gap)
        rep = self.model.boundary_representation
        agg = rep.boundary_aggregation
        a, b = rep.boundary_enum(F.pad(ctx, (0, 0, 0, size - n))[None])
        s = self.stages[0](band, a[0], b[0])
        t = self.stages[1](band, a[0], b[0])
        lo = s.softmax(-1) @ agg.W2_s(a[0])[:n]
        hi = t.T.softmax(-1) @ agg.W2_e(b[0])[:n]
        pad = (0, 0, 0, size - n)
        val = self.stages[2](band, F.pad(lo, pad), F.pad(hi, pad), last=True)
        cutoff = self.model.span_scoring.mlp_cls(cls[None]).reshape(())
        if not cutoff.isfinite() or cutoff <= -5000:
            raise ArithmeticError("Untrusted cutoff")
        return s, t, val, cutoff
