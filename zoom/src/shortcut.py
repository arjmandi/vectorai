"""Finite steps through a frozen reader, and losses for preserving its answer under competition."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as f

from .inside_head import divergence


@dataclass(frozen=True)
class Path:
    layers: tuple
    ends: tuple

    def __post_init__(self):
        if (
            len(self.layers) != len(self.ends)
            or not self.ends
            or self.ends[-1] != 12
            or any(
                not 0 <= a <= j < b <= 12
                for a, j, b in zip((0, *self.ends[:-1]), self.layers, self.ends, strict=True)
            )
        ):
            raise ValueError("Invalid teacher partition")

    def mapping(self):
        return {k: i + 1 for i, k in enumerate(self.ends)}


def collapse(edges, depth, required=(4, 6, 8)):
    """Find a chain with minimum additive error. Interval costs are measured at teacher states."""
    table = {(0, 0): (0.0, (), ())}
    for count in range(1, depth + 1):
        for (start, end, j), weight in edges.items():
            if not (0 <= start <= j < end <= 12 and math.isfinite(weight) and weight >= 0.0):
                raise ValueError("Invalid edge")
            if any(start < k < end for k in required) or (start, count - 1) not in table:
                continue
            cost, selected, through = table[(start, count - 1)]
            y = (cost + weight, (*selected, j), (*through, end))
            if (end, count) not in table or y < table[(end, count)]:
                table[end, count] = y
    if (12, depth) not in table:
        raise ValueError("No compatible trajectory")
    c, j, e = table[12, depth]
    return Path(j, e), c


def square(delta):
    """Mean Bernoulli KL over continuous rival thresholds, in natural-log units."""
    z = delta * 0.5
    k = z.abs()
    t = k.clamp(min=0.035)
    exact = t / torch.tanh(t) - 1.0
    z2 = z.square()
    series = z2 * (1.0 / 3.0 + z2 * (-1.0 / 45.0 + z2 * (2.0 / 945.0 - z2 / 4725.0)))
    return torch.where(k < 0.035, series, exact)


def envelope(logits, valid, limit=30):
    """Maximum score over complete spans, with an explicit competing null prediction."""
    a, b = logits[:, 1:].masked_fill(~valid[:, :, None], -torch.inf).unbind(2)
    if a.shape != valid.shape or valid.dtype != torch.bool or limit < 1 or not valid.any(1).all():
        raise ValueError("No valid context")
    end = f.max_pool1d(
        f.pad(b[:, None], (0, limit - 1), value=-torch.inf), limit, stride=1
    ).squeeze(1)
    return (a + end).amax(1) - 0.5 * logits[:, 0].sum(1)


def competitor(student, teacher, valid, temp=1.6):
    """Match the conditional distribution of legal answers and a separate continuous decision."""
    s, t = student[:, 1:], teacher[:, 1:]
    gate = square((envelope(student, valid) - envelope(teacher, valid)) / temp)
    span = divergence(s, t, valid, temperature=temp)
    return 0.5 * span + gate * temp**2


def plain(student, teacher, valid, temp=1.6):
    def density(x):
        return (x / temp).masked_fill(~valid[:, :, None], -1.0e4).log_softmax(1)

    p = density(teacher[:, 1:])
    q = density(student[:, 1:])
    return (p.exp() * (p - q)).sum((1, 2)) * 0.5 * temp**2


def error(logits, teacher, valid, kind, states=None, truth=None):
    if kind not in ("plain", "dynamics", "boundary", "both"):
        raise ValueError("Unrecognized loss")
    fwd = competitor if kind in ("boundary", "both") else plain
    loss = fwd(logits, teacher, valid)
    # Retain a common absolute calibration target in every comparison.
    residual = f.smooth_l1_loss(logits, teacher, reduction="none").mean(-1)
    loss = loss + 0.20 * residual[:, 0] + 0.20 * (residual[:, 1:] * valid).sum(1) / valid.sum(1)
    if kind in ("dynamics", "both"):
        mask = f.pad(valid, (1, 0), value=True)
        displacement = []
        old = None
        for k in (4, 6, 8):
            ref = truth[k]
            e = states[k] - ref
            scale = (ref.square().mean(-1) * mask).sum(1).clamp(min=1e-5)
            delta = (e.square().mean(-1) * mask).sum(1) / scale
            if old is not None:
                delta = delta + 0.5 * ((e - old).square().mean(-1) * mask).sum(1) / scale
            displacement.append(delta)
            old = e
        loss = loss + 2.0 * torch.stack(displacement).mean(0)
    return loss.mean()


def heads(x):
    return x.reshape(*x.shape[:2], 12, 32).transpose(1, 2)


class Layer(nn.Module):
    def __init__(self, w, name):
        super().__init__()
        self.param = nn.ParameterDict(
            {
                k[len(name) :].replace(".", "_"): nn.Parameter(v.clone())
                for k, v in w.items()
                if k.startswith(name)
            }
        )
        self.earlier = {
            k[len(name) :].replace(".", "_"): k[len(name) :] for k in w if k.startswith(name)
        }

    def linear(self, x, key):
        return f.linear(x, self.param[key + "_weight"], self.param[key + "_bias"])

    def norm(self, x, key):
        return f.layer_norm(
            x, (384,), self.param[key + "_weight"], self.param[key + "_bias"], 1.0e-12
        )

    def forward(self, x, valid):
        q, k, v = self.linear(x, "attention_self_qkv").chunk(3, -1)
        u = f.scaled_dot_product_attention(
            heads(q), heads(k), heads(v), attn_mask=valid[:, None, None, :]
        )
        u = u.transpose(1, 2).reshape(*x.shape[:2], 384)
        y = self.linear(u, "attention_output_dense")
        x = self.norm(x + y, "attention_output_LayerNorm")
        z = self.linear(f.gelu(self.linear(x, "intermediate_dense")), "output_dense")
        return self.norm(x + z, "output_LayerNorm")

    def export(self, name):
        return {name + self.earlier[k]: v.detach().contiguous() for k, v in self.param.items()}


class Student(nn.Module):
    def __init__(self, w, path):
        super().__init__()
        self.path = path
        self.frozen = {k: v for k, v in w.items() if k.startswith("embeddings.")}
        self.stack = nn.ModuleList(Layer(w, f"encoder.layer.{i}.") for i in path.layers)
        self.head = Layer(w, "qa_outputs.")

    def encode(self, ids, types):
        w = self.frozen
        x = (
            w["embeddings.word_embeddings.weight"][ids]
            + w["embeddings.token_type_embeddings.weight"][types]
        )
        x = x + w["embeddings.position_embeddings.weight"][: ids.shape[1]]
        return f.layer_norm(
            x, (384,), w["embeddings.LayerNorm.weight"], w["embeddings.LayerNorm.bias"], 1.0e-12
        )

    def forward(self, ids, types, pick, trace=()):
        x = self.encode(ids, types)
        mask = ids != 0
        y = {}
        for layer, t in zip(self.stack, self.path.ends, strict=True):
            x = layer(x, mask)
            if t in trace:
                y[t] = x[pick]
        return f.linear(x[pick], self.head.param["weight"], self.head.param["bias"]), y

    def export(self):
        out = self.head.export("qa_outputs.")
        for i, k in enumerate(self.stack):
            out.update(k.export(f"encoder.layer.{i}."))
        return out
