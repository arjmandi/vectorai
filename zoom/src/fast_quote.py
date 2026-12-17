"""The learned one-exchange reader in MLX, with a choice of positive path solvers."""

from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .aperture import Head, layer_norm
from .beacon import require
from .data import OUT, ROOT
from .feather import solve

SOLVERS = ("host", "metal")
KINDS = ("exchange", "equilibrium", "step")


@lru_cache(maxsize=1)
def kernel():
    return mx.fast.metal_kernel(
        name="vectorai_quote_path",
        input_names=["mass", "edge", "signal"],
        output_names=["result"],
        source=(ROOT / "native" / "quote_path.metal").read_text(),
        ensure_row_contiguous=True,
    )


def path(mass, edge, signal, solver):
    n, k, g = mass.shape
    require(
        min(n, k, g) > 0
        and k <= 512
        and signal.shape == (n, k, g, 12)
        and edge.shape == mass.shape
        and solver in SOLVERS,
        "Expected groups of twelve signals on paths of length one through 512",
    )
    x, y, v = (a.astype(mx.float32) for a in (mass, edge, signal))
    if solver == "host":
        mx.eval(x, y, v)
        return mx.array(solve(np.asarray(x), np.asarray(y), np.asarray(v)))
    require(mx.default_device() == mx.gpu, "The parallel path kernel requires a GPU")
    width = max(32, 1 << (k - 1).bit_length())
    return kernel()(
        inputs=[x, y, v],
        grid=(n * g * 3 * width, 1, 1),
        threadgroup=(width, 1, 1),
        output_shapes=[v.shape],
        output_dtypes=[mx.float32],
    )[0]


def update(m, c, u):
    left = mx.pad(c[:, :-1], [(0, 0), (1, 0), (0, 0)])
    right = c
    prev = mx.pad(u[:, :-1], [(0, 0), (1, 0), (0, 0), (0, 0)])
    after = mx.pad(u[:, 1:], [(0, 0), (0, 1), (0, 0), (0, 0)])
    return (m[..., None] * u + left[..., None] * prev + right[..., None] * after) / (
        m + left + right
    )[..., None]


def transfer(m, c, u, n, v, affinity, links, solver):
    """Factor H into one shared question distribution and a diagonal term per group."""
    # h[batch, group, passage, question] = links[batch, passage, group] * affinity.
    # Work with this factorization to avoid materializing four full attention matrices.
    a = affinity.transpose(0, 2, 1)
    degree = n + a @ links
    incoming = a @ (links[..., None] * u).reshape(*u.shape[:2], 48)
    s = (n[..., None] * v + incoming.reshape(v.shape)) / degree[..., None]
    mass = m + affinity.sum(2, keepdims=True) * links
    sent = affinity @ s.reshape(*s.shape[:2], 48)
    rhs = m[..., None] * u + sent.reshape(u.shape) * links[..., None]
    return path(mass, c, rhs / mass[..., None], solver)


class Model(Head):
    def __init__(self, kind="exchange", solver="host", dtype=mx.float32):
        require(
            kind in KINDS and solver in SOLVERS and dtype in (mx.float32, mx.float16),
            "Unknown proposal",
        )
        self.solver = solver
        self.kind = kind
        file = OUT / (("junction-" if kind == "exchange" else "feather-") + kind + ".safetensors")
        super().__init__(dtype=dtype, path=file)
        self.file = file

    def refine(self, h, q, mask, d, valid, sim, gate, same, old):
        w = self.w

        def linear(x, p):
            return self.linear(x, "refine." + p)

        doc = mx.concatenate([d[:, :, :96], d[:, :, 96:] * 8], axis=-1)
        v = layer_norm(linear(mx.concatenate([doc, h], axis=-1), "context"))
        keys = linear(q, "lookup")
        val = linear(q, "question")
        score = (linear(doc, "keys") @ keys.transpose(0, 2, 1)) / (48**0.5)
        scale = w["refine.focus"]
        score = score + scale[0] * sim + scale[1] * same + scale[2] * old
        rows = mx.where(mask[:, None, :], score, -1e4)
        along = mx.softmax(rows, axis=2, precise=True)
        cols = mx.where(valid[:, :, None], score, -1e4)
        across = mx.softmax(cols, axis=1, precise=True) * mask[:, None, :]
        ask = along @ val
        partner = along @ (across.transpose(0, 2, 1) @ v)
        a = mx.stack(
            [
                rows.max(2),
                along.max(2),
                across.max(2),
                (across * gate[:, None, :]).sum(2),
                (along * same).sum(2),
                (along * sim).sum(2),
            ],
            axis=-1,
        )
        both = mx.concatenate([v, ask, v * ask, partner, v * partner, a], axis=-1)
        x = mx.fast.layer_norm(
            v + nn.gelu(linear(both, "update")),
            w["refine.norm.weight"],
            w["refine.norm.bias"],
            1e-5,
        )
        coeff = linear(x, "coefficients").astype(mx.float32)
        m = 0.1 + nn.softplus(coeff[:, :, :4])
        ok = mx.pad(valid[:, 1:], [(0, 0), (0, 1)])
        c = w["refine.scales"] * mx.sigmoid(coeff[:, :, 4:]) * ok[:, :, None]
        u = x.reshape(*x.shape[:2], 4, 12).astype(mx.float32)
        if self.kind == "exchange":
            # Use two half-log probabilities. A product in half precision can underflow.
            s = rows.astype(mx.float32)
            t = cols.astype(mx.float32)
            affinity = (
                mx.exp(
                    0.5
                    * (
                        (s - mx.logsumexp(s, axis=2, keepdims=True))
                        + (t - mx.logsumexp(t, axis=1, keepdims=True))
                    )
                )
                * valid[:, :, None]
                * mask[:, None, :]
            )
            v = layer_norm(val)
            n = 0.1 + nn.softplus(linear(v, "anchors").astype(mx.float32))
            links = w["refine.maximum"] * mx.sigmoid(linear(x, "links").astype(mx.float32))
            z = transfer(
                m,
                c,
                u,
                n,
                v.reshape(*v.shape[:2], 4, 12).astype(mx.float32),
                affinity,
                links,
                self.solver,
            )
        elif self.kind == "equilibrium":
            z = path(m, c, u, self.solver)
        else:
            z = update(m, c, u)
        z = z.reshape(x.shape).astype(self.dtype)
        local = nn.gelu(linear(mx.concatenate([x, z, z * x], -1), "mix"))
        a = local * valid[:, :, None]
        edges = nn.gelu(
            mx.conv1d(a, w["refine.boundaries.weight"], padding=1) + w["refine.boundaries.bias"]
        )
        return h + linear(local + edges, "finish")

    def __call__(self, q, word, mask, ref, d, name, valid, query_code, gate):
        w = self.w
        q = layer_norm(q.astype(self.dtype))
        ref = layer_norm(ref.astype(self.dtype))
        d = d.astype(self.dtype)
        mean = (q * mask[:, :, None]).sum(1) / mask.sum(1, keepdims=True).astype(self.dtype)
        request = self.linear(mx.concatenate([q[:, 0], mean, ref], axis=-1), "request")
        keys = self.linear(q, "question")
        values = self.linear(q, "focus")
        raw, local = d[:, :, :64], d[:, :, 64:96]
        old = (raw @ keys.transpose(0, 2, 1)) * 0.125
        same = (name[:, :, None] == word[:, None, :]) & mask[:, None, :]
        affinity = mx.where(mask[:, None, :], old, -1e4)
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
        h = nn.gelu(self.linear(z, "mix"))
        for j, dil in enumerate([1, 2, 4, 8]):
            key = f"steps.{j}"
            v = mx.conv1d(h * valid[:, :, None], w[key + ".weight"], padding=2 * dil, dilation=dil)
            h = h + 0.5 * nn.gelu(v + w[key + ".bias"])
        sim = d[:, :, 96:] @ query_code.astype(self.dtype).transpose(0, 2, 1)
        h = self.refine(h, q, mask, d, valid, sim, gate.astype(self.dtype), same, old)
        return mx.where(valid[:, :, None], self.linear(h, "output"), -1e4)
