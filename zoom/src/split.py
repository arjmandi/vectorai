"""Decompose a twelve-layer span reader. MLX model, CPU packed text boundaries."""

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .net import Net

WIDTH = 384
QMAX = 64
DMAX = 320
DUMMY = {
    "short": [101, 102],
    "mask": [101] + [103] * 13 + [1029, 102],
    "who": [101, 2040, 2003, 1996, 2711, 1999, 2023, 3160, 1029, 102],
    "plain": [101, 2054, 2003, 1996, 3437, 2000, 2023, 3160, 1029, 102],
}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def tokens(t, strings, side):
    t.enable_truncation(max_length=DMAX - 1 if side == "doc" else QMAX - 2)
    raw = t.encode_batch(strings, add_special_tokens=False)
    if side == "doc":
        ids = [[*r.ids, 102] for r in raw]
        offsets = [[*r.offsets, (0, 0)] for r in raw]
    elif side == "query":
        ids = [[101, *r.ids, 102] for r in raw]
        offsets = None
    else:
        raise ValueError(side)
    if not ids:
        raise ValueError("Missing input records")
    return ids, offsets


def embed(net, ids, types, position):
    w = net.w
    u = w["embeddings.word_embeddings.weight"][ids]
    h = w["embeddings.token_type_embeddings.weight"][types]
    p = w["embeddings.position_embeddings.weight"][position]
    return net.norm(u + h + p, "embeddings.LayerNorm")


def layers(net, x, visible, start, end):
    mask = visible[:, None, None, :]
    for i in range(start, end):
        p = f"encoder.layer.{i}."
        qkv = net.linear(x, p + "attention.self.qkv")
        a = net.linear(net.att(qkv, mask), p + "attention.output.dense")
        x = net.norm(x + a, p + "attention.output.LayerNorm")
        b = net.linear(nn.gelu(net.linear(x, p + "intermediate.dense")), p + "output.dense")
        x = net.norm(x + b, p + "output.LayerNorm")
    return x


def projected(net, x, visible, cut):
    return net.linear(layers(net, x, visible, cut, net.layers), "qa_outputs")


def upper_keys(name, cut):
    return name.startswith("qa_outputs") or (
        name.startswith("encoder.layer.") and int(name.split(".")[2]) >= cut
    )


def create_codes(net, segments, side, cuts=(8,), anchor="short", batch=32):
    """Compute each lower prefix once per query or source. Return contiguous states."""
    counts = np.array([len(row) for row in segments], int)
    order = np.argsort(counts, kind="stable")
    offsets = np.r_[0, np.cumsum(counts)]
    result = {k: np.empty((offsets[-1], WIDTH), np.float16) for k in cuts}
    first = DUMMY[anchor] if side == "doc" else []
    pad = len(first)
    for base in range(0, len(counts), batch):
        sel = order[base : base + batch]
        width = math.ceil((counts[sel[-1]] + pad) / 8) * 8
        data = np.zeros((len(sel), width), np.int32)
        ty = np.zeros_like(data)
        pos = np.arange(width, dtype=np.int32)
        if pad:
            data[:, :pad] = first
            pos[pad - 1 :] = np.arange(15, 15 + width - pad + 1)
            ty[:, pad:] = 1
        for j, i in enumerate(sel):
            data[j, pad : pad + counts[i]] = segments[i]
        ids = mx.array(data)
        x = embed(net, ids, mx.array(ty), mx.array(pos))
        start = 0
        for cut in sorted(cuts):
            if not 0 <= cut <= net.layers:
                raise ValueError("Invalid split")
            x = layers(net, x, ids != 0, start, cut)
            arr = np.array(x)
            for j, i in enumerate(sel):
                result[cut][offsets[i] : offsets[i + 1]] = arr[j, pad : pad + counts[i]]
            start = cut
    return result, offsets


def compress(data, bits):
    if bits == 16:
        return data.astype("e"), np.empty(0, "e")
    if bits not in [4, 8]:
        raise ValueError("Expected 4, 8 or 16 bits")
    from .phrases import quantize

    codes = []
    scales = []
    for i in range(0, len(data), 8192):
        x, y = quantize(data[i : i + 8192].astype("f"), bits)
        codes.append(x)
        scales.append(y)
    return np.concatenate(codes), np.concatenate(scales)


def expand(code, scale):
    if not len(scale):
        return code.astype("e", copy=False)
    from .phrases import decode

    h = np.empty((len(code), WIDTH), dtype="e")
    for i in range(0, len(code), 8192):
        h[i : i + 8192] = decode(code[i : i + 8192], scale[i : i + 8192])
    return h


@dataclass
class Blocks:
    hidden: object
    ptr: np.ndarray
    token: np.ndarray | None = None
    offset: np.ndarray | None = None
    digest: np.ndarray | None = None
    ends: np.ndarray | None = None

    @property
    def length(self):
        return np.diff(self.ptr)

    def sized(self, idx):
        return self.ptr[idx + 1] - self.ptr[idx]


def prepare(net, texts, side, cut, anchor="short", bits=16, batch=32, keep_ids=True):
    ids, offset = tokens(net.t, texts, side)
    h, ptr = create_codes(net, ids, side, (cut,), anchor, batch)
    return blocks(h[cut], ptr, ids, offset, texts, bits, keep_ids)


def blocks(h, ptr, ids, offset, texts, bits=16, keep_ids=True):
    token = np.concatenate([np.asarray(x, "u2") for x in ids]) if keep_ids else None
    if offset is not None:
        off = np.concatenate([np.asarray(x, "i4") for x in offset])
        sha = np.array([digest(t) for t in texts], dtype="S64")
        ends = np.asarray([len(t.rstrip()) for t in texts], dtype="i4")
    else:
        off = sha = ends = None
    v = mx.array(expand(*compress(h, bits)))
    mx.eval(v)
    return Blocks(v, ptr, token, off, sha, ends)


def store(block, path, bits, cut, anchor):
    code, scale = compress(np.array(block.hidden), bits)
    with Path(path).open("wb") as f:
        np.savez(
            f,
            version=1,
            bits=bits,
            cut=cut,
            anchor=anchor,
            code=code,
            scale=scale,
            ptr=block.ptr,
            offset=block.offset,
            digest=block.digest,
            ends=block.ends,
        )


def load(path):
    with np.load(path, allow_pickle=False) as f:
        if f["version"].item() != 1:
            raise ValueError("Unexpected document cache")
        x = mx.array(expand(f["code"], f["scale"]))
        mx.eval(x)
        return (
            Blocks(x, f["ptr"], None, f["offset"], f["digest"], f["ends"]),
            int(f["cut"]),
            str(f["anchor"]),
        )


def combine(questions, docs, qi, di, want_ids=False):
    """Pack variable lengths and eliminate the holes left by temporary placeholders."""
    u = questions.sized(qi)
    w = docs.sized(di)
    width = math.ceil((u + w).max() / 8) * 8
    pos = np.arange(width, dtype="i4")[None, :]
    a = np.where(pos < u[:, None], questions.ptr[qi, None] + pos, 0).astype("i4")
    rel = pos - u[:, None]
    doc = (rel >= 0) & (rel < w[:, None])
    b = np.where(doc, docs.ptr[di, None] + rel, 0).astype("i4")
    valid = rel < w[:, None]
    qm = mx.array(a)
    dm = mx.array(b)
    isdoc = mx.array(doc)
    h = mx.where(isdoc[:, :, None], docs.hidden[dm], questions.hidden[qm])
    if not want_ids:
        return h, mx.array(valid), u, w
    full = np.where(doc, docs.token[b], questions.token[a])
    full[~valid] = 0
    legal = (doc & (rel < w[:, None] - 1)) | (pos == 0)
    return h, mx.array(valid), mx.array(full.astype("i4")), isdoc.astype(mx.int32), mx.array(legal)


def batch_decode(values, doc, idx, qlen, dlen, max_tokens=30):
    """Decode legal source spans in a vectorized batch. Same tie order as src.read.decode."""
    n = len(idx)
    rows = np.arange(n)
    m = int(np.max(dlen, initial=2)) - 1
    m = max(1, m)
    t = np.arange(m)[None, :]
    valid = t < dlen[:, None] - 1
    z = values[rows[:, None], np.where(valid, t + qlen[:, None], 0)]
    z[~valid] = -np.inf
    a, b = z[:, :, 0], z[:, :, 1]
    end = np.pad(b, ((0, 0), (0, max_tokens - 1)), constant_values=-np.inf)
    pair = (
        a[:, :, None] + np.lib.stride_tricks.sliding_window_view(end, max_tokens, axis=1)
    ).reshape(n, -1)
    best = pair.argmax(1)
    score = pair[rows, best].copy()
    pair[rows, best] = -np.inf
    i = best // max_tokens
    j = best % max_tokens
    ptr = doc.ptr[idx]
    lo = doc.offset[ptr + i, 0]
    hi = doc.offset[ptr + i + j, 1]
    gap = score - np.maximum(-1.0e3, pair.max(1))
    trunc = doc.offset[doc.ptr[idx + 1] - 2, 1] < doc.ends[idx]
    out = np.column_stack(
        [lo, hi, score, values[:, 0].sum(1), gap, j + 1, qlen + dlen, trunc]
    ).astype("f")
    out[dlen == 1] = np.column_stack(
        [
            np.tile([0, 0, -1.0e3, 0, 0, 0], (np.sum(dlen == 1), 1)),
            (qlen + dlen)[dlen == 1],
            np.ones(np.sum(dlen == 1)),
        ]
    )
    return out


class SplitReader:
    def __init__(self, net, doc, cut, anchor="short"):
        self.net = net
        self.doc = doc
        self.cut = cut
        self.anchor = anchor
        self.lookup = {b.decode(): i for i, b in enumerate(doc.digest)}
        self.questions = None
        self.requests = {}

    @classmethod
    def from_disk(cls, path, checkpoint=None):
        net = Net("reader")
        doc, cut, anchor = load(path)
        if checkpoint is not None:
            restore_weights(net, checkpoint, cut, anchor)
        return cls(net, doc, cut, anchor)

    def begin(self, texts):
        self.requests = {q: i for i, q in enumerate(texts)}
        self.questions = prepare(self.net, texts, "query", self.cut, batch=64, keep_ids=False)

    def __call__(self, pairs, batch=32):
        qs, ps = zip(*pairs, strict=True)
        if self.questions is None or any(q not in self.requests for q in qs):
            self.begin(list(dict.fromkeys(qs)))
        qi = np.asarray([self.requests[q] for q in qs])
        di = np.asarray([self.lookup[digest(t)] for t in ps])
        return self.run(qi, di, batch)

    def run(self, qi, di, batch=32):
        q = self.questions
        d = self.doc
        length = q.sized(qi) + d.sized(di)
        order = np.argsort(length, kind="stable")
        out = np.empty((len(qi), 8), "f")
        for s in range(0, len(qi), batch):
            sel = order[s : s + batch]
            h, mask, u, w = combine(q, d, qi[sel], di[sel])
            y = np.array(projected(self.net, h, mask, self.cut).astype(mx.float32))
            out[sel] = batch_decode(y, d, di[sel], u, w)
        return out


def restore_weights(net, path, cut, anchor):
    weights, info = mx.load(str(path), return_metadata=True)
    if int(info["cut"]) != cut or info["anchor"] != anchor:
        raise ValueError("Checkpoint mismatch")
    if set(weights) != {k for k in net.w if upper_keys(k, cut)}:
        raise ValueError("Unexpected upper module")
    net.w.update({k: v.astype(mx.float16) for k, v in weights.items()})
    mx.eval(net.w)
