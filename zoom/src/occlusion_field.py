"""Restriction of frozen attention and exact local motion at every layer."""

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as f

from .edge_data import pairs
from .edge_reader import BLOCK, HEADS, D, linear, norm

FAMILIES = ("mass", "first", "motion", "signed")
SUMMARIES = ("mean", "peak")


def restrictions(attention, values, start, stop):
    """One block of key positions. Support near-unit masses using the retained sum."""
    small = attention[:, :, start:stop]
    total = attention.sum(-1, keepdim=True)
    before = (attention @ values) / total
    removed = small.sum(-1, keepdim=True)
    mass = removed / total
    kept = total - removed
    partial = small @ values[:, start:stop]
    change = mass * before - partial / total
    relative = change / (kept / total).clamp(min=1e-100)
    uncertain = kept <= 1e-6 * total
    if uncertain.any():
        surviving = attention.clone()
        surviving[:, :, start:stop] = 0
        denominator = surviving.sum(-1, keepdim=True)
        if torch.any(denominator <= 0):
            raise ArithmeticError("Empty retained attention")
        relative = torch.where(uncertain, (surviving @ values) / denominator - before, relative)
    return mass, change, relative


def moments(attention, values, segments):
    """Head x query x token. Compute all deletions in the work of one attention product."""
    if (
        attention.ndim != 3
        or values.ndim != 3
        or attention.shape[0] != values.shape[0]
        or attention.shape[2] != values.shape[1]
    ):
        raise ValueError("Check attention geometry")
    a = attention.double()
    v = values.double()
    normal = a.sum(-1, keepdim=True)
    mean = (a @ v) / normal
    rms = mean.norm(dim=-1).clamp(min=1e-10)
    outputs = []
    for start, stop in segments:
        if start <= 0 or stop >= a.shape[-1] or stop <= start:
            raise ValueError("A segment cannot remove the two endpoints")
        q = a[:, :, start:stop]
        mass = q.sum(-1, keepdim=True) / normal
        first = mass * mean - (q @ v[:, start:stop]) / normal
        full = first / (1 - mass).clamp(min=1e-100)
        if (mass > 1 - 1e-6).any():
            mass, first, full = restrictions(a, v, start, stop)
        size = full.norm(dim=-1) / rms
        signed = (full * mean).sum(-1) / rms.square()
        outputs.append(torch.stack([mass[:, :, 0], first.norm(dim=-1) / rms, size, signed], dim=-1))
    return torch.stack(outputs, dim=0)


@dataclass
class Source:
    lines: np.ndarray
    fields: np.ndarray
    shared: np.ndarray


def geometry(record):
    lines = np.asarray(record.lines)
    selected = np.setdiff1d(np.unique(lines), [-1])
    ranges = []
    for j in selected:
        loc = np.flatnonzero(lines == j)
        if loc[-1] - loc[0] + 1 != len(loc):
            raise ValueError("Sentence positions must be contiguous")
        ranges.append((int(loc[0]), int(loc[-1]) + 1))
    markers = sorted(set(x for group in record.locations for x in group))
    if not markers or not ranges:
        raise ValueError("Require observed entities and source words")
    address = {k: i for i, k in enumerate(markers)}
    use = np.zeros((len(record.locations), len(markers)), "d")
    for k, group in enumerate(record.locations):
        for x in group:
            use[k, address[x]] += 1
    survivors = use[None] * (lines[markers][None, None, :] != selected[:, None, None])
    normalized = survivors / survivors.sum(2, keepdims=True).clip(min=1.0)
    return (
        selected,
        tuple(ranges),
        torch.tensor(markers, dtype=torch.long),
        torch.from_numpy(normalized),
    )


def tap(reader, x, k, markers):
    """Match the inference kernel, separately computing the probabilities for a few rows."""
    n = len(x)
    w = reader.w
    p = f"encoder.encoder.layer.{k}."
    data = f.linear(x, *reader.proj[k]).view(n, 3, HEADS, BLOCK).permute(1, 2, 0, 3)
    q, key, v = data.unbind(0)
    if k == 11:
        att = torch.softmax((q @ key.transpose(-1, -2)) / math.sqrt(BLOCK), dim=-1)
        marked = att.index_select(1, markers)
        y = att @ v
    else:
        y = f.scaled_dot_product_attention(q[None], key[None], v[None])[0]
        att = None
        marked = torch.softmax(
            (q.index_select(1, markers) @ key.transpose(-1, -2)) / math.sqrt(BLOCK), dim=-1
        )
    value = y.transpose(0, 1).reshape(n, D)
    z = norm(
        w, p + "attention.output.LayerNorm", x + linear(w, p + "attention.output.dense", value)
    )
    a = f.gelu(linear(w, p + "intermediate.dense", z))
    x = norm(w, p + "output.LayerNorm", z + linear(w, p + "output.dense", a))
    return x, att, marked, v


def pool(values, groups):
    """Average over the surviving mentions of each entity, then over attention heads."""
    s, h, m, family = values.shape
    if groups.shape[0] != s or groups.shape[-1] != m:
        raise ValueError("Mentions do not match")
    rows = values.transpose(1, 2).reshape(s, m, h * family)
    summary = (groups @ rows).reshape(s, groups.shape[1], h, family)
    center = summary.mean(dim=2)
    peak = summary.abs().amax(dim=2)
    return torch.stack((center, peak), dim=-1).float()


def shared(clues, lines):
    """ATLOP's original pooled focus on each sentence for each directed pair."""
    weights = clues.new_zeros((len(lines), int(lines.max()) + 1))
    ids = np.flatnonzero(lines >= 0)
    weights[ids, lines[ids]] = 1.0
    h, t = pairs(len(clues))
    blocks = []
    for i in range(0, len(h), 128):
        mass = (clues[h[i : i + 128]] * clues[t[i : i + 128]]).mean(1)
        mass = mass / (mass.sum(1, keepdim=True) + 1e-5)
        blocks.append(mass @ weights)
    if not blocks:
        return np.zeros((weights.size(1), 0), "f")
    return torch.cat(blocks).numpy().T


@torch.inference_mode()
def encode(reader, record, depths=(0,), measure=True):
    ids, parts, markers, groups = geometry(record)
    x = reader.start(record.tokens)
    saved = {}
    out = []
    for k in range(12):
        if 12 - k in depths:
            saved[12 - k] = x
        x, att, selected, v = tap(reader, x, k, markers)
        if measure:
            out.append(pool(moments(selected, v, parts), groups))
    saved[0] = x
    raw = reader.read(x, att, record)
    _, clues = reader.subjects(x, att, record.locations)
    focus = shared(clues, np.asarray(record.lines))[ids]
    values = (
        torch.stack(out, dim=2).numpy()
        if measure
        else np.zeros((len(ids), len(record.locations), 0, 4, 2), "f")
    )
    if not np.isfinite(values).all() or not np.isfinite(focus).all():
        raise ValueError("Non-finite local field")
    return Source(ids, values, focus), saved, att, raw
