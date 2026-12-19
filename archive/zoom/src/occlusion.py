"""Withhold one sentence, retain original positions, compare surviving directed pairs."""

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as f

from .edge_data import pairs
from .edge_reader import BLOCK, HEADS, D, Packed, linear, norm

DEPTHS = (0, 1, 3, 6, 12)
THRESHOLD = -0.5
PROPOSE = -7.0


@dataclass(frozen=True)
class Case:
    sentence: int
    tokens: torch.Tensor
    entities: np.ndarray
    rows: np.ndarray
    record: Packed


def case(record, sentence):
    if sentence < 0 or sentence not in record.lines:
        raise ValueError("The sentence has no visible tokens")
    lines = np.asarray(record.lines)
    keep = np.flatnonzero(lines != sentence)
    if len(keep) < 2 or keep[0] != 0 or keep[-1] != len(lines) - 1:
        raise ValueError("The special tokens must survive")
    address = np.full(len(lines), -1)
    address[keep] = np.arange(len(keep))
    survivors = [
        tuple(int(address[x]) for x in group if address[x] >= 0) for group in record.locations
    ]
    entities = np.asarray([i for i, group in enumerate(survivors) if group], dtype=np.int64)
    h, t = pairs(len(entities))
    old = len(survivors)
    selected = entities[h] * (old - 1) + entities[t] - (t > h)
    block = Packed(
        tuple(record.tokens[x] for x in keep),
        tuple(survivors[x] for x in entities),
        tuple(record.lines[x] for x in keep),
        len(keep),
    )
    return Case(sentence, torch.from_numpy(keep), entities, selected, block)


def cases(record):
    return [case(record, k) for k in sorted(set(record.lines) - {-1})]


def normalize(att, kept):
    """Condition the final attention on surviving tokens without recomputing hidden states."""
    a = att.index_select(1, kept).index_select(2, kept)
    return a / a.sum(dim=-1, keepdim=True)


@torch.inference_mode()
def write(reader, record, depths=DEPTHS):
    chosen = set(depths) | {0}
    if not chosen.issubset(DEPTHS):
        raise ValueError("Unsupported checkpoints")
    x = reader.start(record.tokens)
    saved = {}
    for layer in range(12):
        if 12 - layer in chosen:
            saved[12 - layer] = x
        x, att = reader.next(x, layer, layer == 11)
    saved[0] = x
    raw = reader.read(x, att, record)
    return saved, att, raw


@torch.inference_mode()
def resolve(reader, target, saved, att, depth):
    if depth not in saved or depth not in DEPTHS:
        raise ValueError("No matching state")
    x = saved[depth].index_select(0, target.tokens)
    if depth == 0:
        att = normalize(att, target.tokens)
    for k in range(12 - depth, 12):
        x, att = reader.next(x, k, k == 11)
    return x, att


@torch.inference_mode()
def read(reader, target, saved, att, depth):
    x, a = resolve(reader, target, saved, att, depth)
    return reader.read(x, a, target.record)


def masked_block(reader, x, k, keep):
    n = len(x)
    w = reader.w
    p = f"encoder.encoder.layer.{k}."
    data = f.linear(x, *reader.proj[k]).view(n, 3, HEADS, BLOCK).permute(1, 2, 0, 3)
    q, key, v = data.unbind(0)
    logits = (q @ key.transpose(-1, -2)) / math.sqrt(BLOCK)
    logits.masked_fill_(~keep[None, None, :], float("-inf"))
    att = torch.softmax(logits, dim=-1)
    value = (att @ v).transpose(0, 1).reshape(n, D)
    z = norm(
        w, p + "attention.output.LayerNorm", x + linear(w, p + "attention.output.dense", value)
    )
    a = f.gelu(linear(w, p + "intermediate.dense", z))
    return norm(w, p + "output.LayerNorm", z + linear(w, p + "output.dense", a)), att


@torch.inference_mode()
def independent(reader, record, target):
    """Full-length reference. No masked column may be read anywhere in any layer."""
    x = reader.start(record.tokens)
    keep = torch.zeros(len(x), dtype=torch.bool)
    keep[target.tokens] = True
    for layer in range(12):
        x, att = masked_block(reader, x, layer, keep)
    small = x[target.tokens]
    cols = att[:, target.tokens][:, :, target.tokens]
    return reader.read(small, cols, target.record)


def sparse(original, alternative, case_rows, offset, depth):
    """Carry all initial candidates and any new positive. The reference is kept separate."""
    raw = original[case_rows]
    if alternative.shape != raw.shape or not np.isfinite(alternative).all():
        raise ValueError("Missing or non-finite response")
    floor = THRESHOLD if depth == 12 else -5
    k, r = np.nonzero((raw > PROPOSE) | (alternative > floor))
    keys = (case_rows[k] + offset) * 96 + r
    if len(keys) and (keys.max() >= 2**31 or (np.diff(keys) <= 0).any()):
        raise OverflowError("Incorrect compact key")
    return keys.astype("i"), alternative[k, r].astype("f")


def recover(ids, values, where, missing=-100.0):
    """Sorted sparse lookup within one or more requests."""
    if len(ids) != len(values) or np.any(np.diff(ids) <= 0):
        raise ValueError("Unsorted sparse response")
    result = np.full(len(where), missing, dtype=values.dtype)
    ix = np.searchsorted(ids, where)
    valid = np.flatnonzero(ix < len(ids))
    valid = valid[ids[ix[valid]] == where[valid]]
    result[valid] = values[ix[valid]]
    return result
