"""Live interaction between separate question and passage states from the search encoder."""

import math
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from . import aperture
from .address_kernel import kernel
from .index import pack
from .library import serialize
from .net import Net


class Upper(Net):
    """Just the adapters and the jointly computed part of the reader."""

    def __init__(self, path, dtype=mx.float16):
        self.w = {k: v.astype(dtype) for k, v in mx.load(str(path)).items()}
        self.layers = sum(k.endswith(".qkv.weight") for k in self.w)
        self.dtype = dtype
        self.eps = 1.0e-12
        self.h, self.d = 12, 32
        if not self.layers or self.w["sep"].shape != (2, 384):
            raise ValueError("Invalid interaction network")
        mx.eval(self.w)

    def document(self, x):
        return self.linear(x, "document")

    def adapt(self, x, ref):
        return self.linear(x, "question"), self.linear(ref, "null")

    def project(self, q, qok, doc, dok, ref):
        n = len(q)
        x = mx.concatenate(
            [ref[:, None, :], doc, q, mx.broadcast_to(self.w["sep"], (n, 2, 384))], axis=1
        )
        valid = mx.concatenate(
            [mx.ones((n, 1), mx.bool_), dok, qok, mx.ones((n, 2), mx.bool_)], axis=1
        )
        mask = valid[:, None, None, :]
        for j in range(self.layers):
            p = f"blocks.{j}."
            att = self.att(self.linear(x, p + "qkv"), mask)
            x = self.norm(x + self.linear(att, p + "dense"), p + "norm")
            v = nn.gelu(self.linear(x, p + "up"))
            x = self.norm(x + self.linear(v, p + "down"), p + "ln")
        scores = self.linear(x[:, : 1 + doc.shape[1]], "response")
        return mx.where(valid[:, : 1 + doc.shape[1], None], scores, -10000.0)


def quantize(x):
    a = x.astype(mx.float32)
    scale = mx.maximum(mx.abs(a).max(-1, keepdims=True), 1.0e-5) / 127
    return mx.clip(mx.round(a / scale), -127, 127).astype(mx.int8), scale.astype(mx.float16)


@dataclass
class Memory:
    code: mx.array
    scale: mx.array

    def lookup(self, indices, dtype=mx.float16):
        rows = mx.array(indices.astype("i"))
        return self.code[rows].astype(dtype) * self.scale[rows].astype(dtype)


class Writer:
    def __init__(self, pointer, upper):
        self.first = pointer
        self.upper = upper
        self.chunks = []

    def document(self, x):
        a = self.first.document(x)
        code, scale = quantize(self.upper.document(x))
        mx.eval(a, code, scale)
        self.chunks.append((np.array(code), np.array(scale)))
        return a

    def store(self, path, bank):
        length = bank.length
        order = np.argsort(length, kind="stable")
        codes = np.empty((len(bank.token), 384), "i1")
        scales = np.empty((len(bank.token), 1), "f2")
        cursor = 0
        for values, radius in self.chunks:
            for i, j in enumerate(order[cursor : cursor + len(values)]):
                section = slice(bank.ptr[j], bank.ptr[j + 1])
                codes[section] = values[i, 1 : length[j] + 1]
                scales[section] = radius[i, 1 : length[j] + 1]
            cursor += len(values)
        self.chunks.clear()
        if cursor != len(length) or not np.isfinite(scales).all() or scales.min() <= 0:
            raise ValueError("Incomplete quantized state")
        np.savez(
            path / "extra.npz",
            code=codes,
            scale=scales,
            ptr=bank.ptr,
            token=bank.token.astype("u2"),
        )


def write(folder, encoder, head, upper, docs):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    writer = Writer(head, upper)
    bank = aperture.encode(encoder, writer, docs, "doc", batch=24)
    serialize(docs, None, folder / "index.vzm", codes=pack(bank.pooled))
    aperture.save(bank, folder / "tokens.npz", 8)
    writer.store(folder, bank)
    return sum((folder / k).stat().st_size for k in ("index.vzm", "tokens.npz", "extra.npz"))


def load(folder, bank):
    with np.load(Path(folder) / "extra.npz") as f:
        if not np.array_equal(f["ptr"], bank.ptr) or not np.array_equal(f["token"], bank.token):
            raise ValueError("Mismatched token address space")
        memory = Memory(mx.array(f["code"]), mx.array(f["scale"]))
        mx.eval(memory.code, memory.scale)
    if memory.code.shape != (len(bank.token), 384) or memory.scale.shape != (len(bank.token), 1):
        raise ValueError("Wrong number of stored token states")
    return memory


def infer(net, memory, question, docs, row, doc_id, rank, batch=32):
    """Score only the purchased pairs. Question adapters run once per participating question."""
    if len(doc_id) == 0:
        return np.empty((0, 6), "f"), 0
    qlen = question.length[row]
    dlen = np.minimum(docs.length[doc_id], 381 - qlen)
    if dlen.min() <= 0 or qlen.min() <= 0 or batch < 1:
        raise ValueError("Invalid or empty input")
    active, pos = np.unique(row, return_inverse=True)
    features, _, keep = aperture.lookup(question, active)
    z, ref = net.adapt(features, mx.array(question.ref[active]))
    order = np.argsort(dlen + qlen, kind="stable")
    result = np.empty((len(row), 6), "f")
    used = 0
    for start in range(0, len(row), batch):
        take = order[start : start + batch]
        qi = mx.array(pos[take].astype("i"))
        wq = int(qlen[take].max())
        wd = int(dlen[take].max())
        width = math.ceil((wq + wd + 3) / 8) * 8
        used += len(take) * width
        slots = np.arange(width - wq - 3)[None, :]
        mask = slots < dlen[take, None]
        index = docs.ptr[doc_id[take], None] + np.where(mask, slots, 0)
        data = memory.lookup(index, net.dtype)
        zlog = net.project(z[qi, :wq], keep[qi, :wq], data, mx.array(mask), ref[qi])
        value = np.array(zlog.astype(mx.float32))
        regions = np.column_stack(
            [
                np.arange(len(take)),
                np.ones(len(take)),
                dlen[take] + 1,
                rank[take],
                np.zeros(len(take)),
            ]
        ).astype("i")
        result[take] = kernel().decode(value, regions, 30)
    return result, used
