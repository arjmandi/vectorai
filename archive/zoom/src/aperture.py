"""Capture the same retrieval pass for document ranking and lower-cost span forecasts."""

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .address_kernel import kernel
from .data import OUT
from .index import pack
from .net import PROMPT, normalize
from .split import embed, layers


def layer_norm(x):
    return mx.fast.layer_norm(x, None, None, 1e-5)


@dataclass
class Source:
    ptr: np.ndarray
    token: np.ndarray
    spans: np.ndarray
    code: mx.array | None
    pooled: np.ndarray
    ref: np.ndarray | None = None

    def ids(self, i):
        return self.token[self.ptr[i] : self.ptr[i + 1]]

    def coordinates(self, i, left, right):
        if not 0 <= left < right <= self.ptr[i + 1] - self.ptr[i]:
            raise ValueError("Invalid answer token interval")
        row = self.ptr[i]
        return int(self.spans[row + left, 0]), int(self.spans[row + right - 1, 1])

    @property
    def length(self):
        return np.diff(self.ptr)


class Head:
    def __init__(self, tag="main", dtype=mx.float16, path=None):
        self.dtype = dtype
        path = path or OUT / f"aperture-{tag}.safetensors"
        self.w = {
            k: (v.transpose(0, 2, 1) if v.ndim == 3 else v).astype(dtype)
            for k, v in mx.load(str(path)).items()
        }
        mx.eval(self.w)

    def linear(self, x, p):
        return mx.addmm(self.w[p + ".bias"], x, self.w[p + ".weight"].T)

    def document(self, x):
        return self.linear(layer_norm(x), "doc")

    def query(self, q, mask, ref):
        q = layer_norm(q)
        q0 = (q * mask[:, :, None]).sum(1) / mask.sum(1, keepdims=True).astype(self.dtype)
        request = self.linear(mx.concatenate([q[:, 0], q0, layer_norm(ref)], axis=-1), "request")
        return self.linear(q, "question"), self.linear(q, "focus"), request

    def forward(self, question, word, mask, doc, name, ok):
        keys, values, request = question
        raw, local = doc[:, :, :64], doc[:, :, 64:]
        affinity = (raw @ keys.transpose(0, 2, 1)) * 0.125
        same = (name[:, :, None] == word[:, None, :]) & mask[:, None, :]
        affinity = mx.where(mask[:, None, :], affinity, -1.0e4)
        weight = mx.softmax(affinity, axis=2, precise=True)
        aligned = weight @ values
        extra = mx.stack(
            [
                affinity.max(2),
                weight.max(2),
                same.astype(self.dtype).sum(2),
                (weight * same).sum(2),
            ],
            axis=-1,
        )
        z = mx.concatenate([local, local * request[:, None], local * aligned, extra], axis=-1)
        hidden = nn.gelu(self.linear(z, "mix"))
        for j, dil in enumerate([1, 2, 4, 8]):
            key = f"steps.{j}"
            v = mx.conv1d(
                hidden * ok[:, :, None], self.w[key + ".weight"], padding=2 * dil, dilation=dil
            )
            hidden = hidden + 0.5 * nn.gelu(v + self.w[key + ".bias"])
        return mx.where(ok[:, :, None], self.linear(hidden, "output"), -1.0e4)


def encode(net, head, strings, side, batch=64, limit=384):
    """Use one forward pass for the prior embedding and the ninth-layer cache."""
    if side not in ["query", "doc"] or not strings:
        raise ValueError("Expected questions or source texts")
    query = side == "query"
    net.t.enable_truncation(max_length=limit)
    prefix = PROMPT if query else ""
    first = len(net.t.encode(prefix).ids) - 1 if query else 1
    items = net.t.encode_batch([prefix + s for s in strings])
    n = len(items)
    lengths = np.array([len(row.ids) for row in items])
    if np.any(lengths <= first + 1):
        raise ValueError("An input has no lexical tokens")
    ptr = np.r_[0, np.cumsum(lengths - first - 1)]
    token = np.empty(ptr[-1], "i")
    spans = np.empty((ptr[-1], 2), "i")
    pooled = np.empty((n, 384), "f")
    if query:
        ref = np.empty((n, 384), "f2")
    else:
        ref = None
    width = 384 if query else 96
    code = np.empty((ptr[-1], width), "f2") if head is not None else None
    order = np.argsort(lengths, kind="stable")
    for lo in range(0, n, batch):
        sel = order[lo : lo + batch]
        m = math.ceil(lengths[sel[-1]] / 8) * 8
        ids = np.zeros((len(sel), m), "i")
        for i, j in enumerate(sel):
            row = items[j]
            ids[i, : lengths[j]] = row.ids
            a = slice(ptr[j], ptr[j + 1])
            token[a] = ids[i, first : lengths[j] - 1]
            spans[a] = np.asarray(row.offsets[first:-1], dtype="i") - len(prefix)
        x = mx.array(ids)
        h = embed(net, x, mx.zeros_like(x), mx.arange(m))
        mid = layers(net, h, x != 0, 0, 9)
        end = layers(net, mid, x != 0, 9, net.layers)[:, 0]
        if head:
            value = mid if query else head.document(mid)
            mx.eval(value, end)
            z = np.array(value)
            if query:
                ref[sel] = z[:, 0]
            for i, j in enumerate(sel):
                code[ptr[j] : ptr[j + 1]] = z[i, first : lengths[j] - 1]
        pooled[sel] = normalize(np.array(end.astype(mx.float32)))
    return Source(ptr, token, spans, None if code is None else mx.array(code), pooled, ref)


def save(bank, path, bits=8):
    fields = dict(
        ptr=bank.ptr, token=bank.token.astype("u2"), spans=bank.spans, pooled=pack(bank.pooled)
    )
    if bank.code is not None:
        raw = np.array(bank.code)
        if bits == 8:
            scale = np.maximum(np.abs(raw).max(1, keepdims=True), 0.0001).astype("f") / 127
            fields["code"] = np.round(raw / scale).clip(-127, 127).astype("i1")
            fields["scale"] = scale.astype("f2")
        elif bits == 16:
            fields["code"] = raw
        else:
            raise ValueError("Unsupported code width")
    with open(path, "wb") as stream:
        np.savez(stream, **fields)


def restore(path):
    from .index import unpack

    with np.load(path, allow_pickle=False) as a:
        code = None
        if "code" in a:
            code = mx.array(a["code"]).astype(mx.float16)
            if "scale" in a:
                code *= mx.array(a["scale"])
            mx.eval(code)
        return Source(a["ptr"], a["token"].astype("i"), a["spans"], code, unpack(a["pooled"]))


def lookup(bank, indices):
    w = int(bank.length[indices].max())
    r = np.arange(w)[None, :]
    exists = r < bank.length[indices, None]
    index = bank.ptr[indices, None] + np.where(exists, r, 0)
    return bank.code[mx.array(index.astype("i"))], mx.array(bank.token[index]), mx.array(exists)


def predict(head, q, d, ids, batch=128, full=False):
    """Every question is projected once even when many passages compete."""
    m, k = ids.shape
    x, query, mask = lookup(q, np.arange(m))
    query_state = head.query(x, mask, mx.array(q.ref))
    token = ids.ravel()
    which = np.repeat(np.arange(m), k)
    length = d.length[token]
    order = np.argsort(length, kind="stable")
    result = np.empty((m * k, 6))
    states = []
    if full:
        states = [None] * (m * k)
    for i in range(0, len(order), batch):
        ix = order[i : i + batch]
        article, name, ok = lookup(d, token[ix])
        subset = mx.array(which[ix].astype("i"))
        logs = head.forward(
            [v[subset] for v in query_state], query[subset], mask[subset], article, name, ok
        )
        value = np.array(logs.astype(mx.float32))
        result[ix] = kernel().anchors(value, length[ix], 30)
        if full:
            for j, r in enumerate(ix):
                states[r] = value[j, : length[r]].copy()
    return result.reshape(m, k, 6), states
