"""Frozen last-attention response on selected claims, without constructing other logits."""

import numpy as np
import torch

from .edge_data import pairs
from .edge_reader import BLOCK, HEADS
from .occlusion import cases


def score(a, b, pairs_, r, weights, bias, rows=32):
    """Select the relation and null rows only. Sum in float32 like the dense classifier."""
    if len(r) == 0:
        return torch.empty(0)
    if (
        a.ndim != 2
        or b.shape != a.shape
        or a.size(1) != BLOCK * HEADS
        or weights.shape != (97, HEADS * BLOCK**2)
        or bias.shape != (97,)
        or len(pairs_) != len(r)
        or min(pairs_) < 0
        or max(pairs_) >= len(a)
        or min(r) < 0
        or max(r) >= 96
    ):
        raise ValueError("Check relation width and addresses")
    grid = (a.reshape(-1, HEADS, BLOCK, 1) * b.reshape(-1, HEADS, 1, BLOCK)).flatten(1)
    all_scores = []
    for i in range(0, len(r), rows):
        hi = i + rows
        t = torch.as_tensor(pairs_[i:hi], dtype=torch.long)
        k = torch.as_tensor(r[i:hi], dtype=torch.long) + 1
        g = grid.index_select(0, t)
        y = (g * weights.index_select(0, k)).sum(1) + bias[k]
        blank = (g * weights[0]).sum(1) + bias[0]
        all_scores.append(y - blank)
    return torch.cat(all_scores)


def restrict(x, att, block, case):
    """Condition marker rows only, then pool the surviving identities."""
    basis = []
    clues = []
    lines = np.asarray(block.lines)
    rows = []
    for e in case.entities:
        loc = tuple(k for k in block.locations[e] if lines[k] != case.sentence)
        if not loc:
            raise ValueError("Entity lacks a surviving mention")
        rows.extend(loc)
        basis.append(x[loc[0]] if len(loc) == 1 else torch.logsumexp(x[list(loc)], 0))
    small = att.index_select(1, torch.tensor(rows)).index_select(2, case.tokens)
    a = small / small.sum(-1, keepdim=True)
    pos = 0
    for loc in case.record.locations:
        end = pos + len(loc)
        clues.append(a[:, pos] if end == pos + 1 else a[:, pos:end].mean(1))
        pos = end
    if pos != len(rows):
        raise ValueError("Marker mismatch")
    return torch.stack(basis), torch.stack(clues)


@torch.inference_mode()
def one(reader, block, x, att, event, keys):
    if not len(keys):
        return np.empty(0, "f")
    selected, positions = np.unique(keys // 96, return_inverse=True)
    i = np.searchsorted(event.rows, selected)
    if (i >= len(event.rows)).any() or not np.array_equal(event.rows[i], selected):
        raise IndexError("Claim not eligible")
    basis, clues = restrict(x, att, block, event)
    h, t = pairs(len(basis))
    a, b, _ = reader.interaction(x.index_select(0, event.tokens), basis, clues, h[i], t[i])
    z = score(a, b, positions, keys % 96, reader.w["bilinear.weight"], reader.w["bilinear.bias"])
    return z.numpy()


def all_omissions(reader, block, panel, x, att, offset, limit=None):
    """One restricted evaluation per deletion, with the original hidden states."""
    calls = cases(block)[:limit]
    if len(calls) != panel.size:
        raise ValueError("Wrong number of omission requests")
    output = []
    for j, event in enumerate(calls):
        start, stop = panel.ptr[j : j + 2]
        if event.sentence != panel.costs["sentence"][j]:
            raise ValueError("Bad intervention order")
        ids = panel.keys[start:stop].astype("l") - int(offset) * 96
        output.append(one(reader, block, x, att, event, ids))
    return np.concatenate(output)
