"""Reference and compact readout with identical twelve-head SDPA inputs."""

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn.functional import scaled_dot_product_attention


@dataclass
class Service:
    k: torch.Tensor
    v: torch.Tensor
    weights: torch.Tensor | None
    numeric: bool

    @property
    def size(self):
        return sum(
            a.numel() * a.element_size() for a in (self.k, self.v, self.weights) if a is not None
        )

    @classmethod
    def build(cls, memories, original=False, numeric=False):
        if not memories or (original and numeric):
            raise ValueError("Check service configuration")
        n = max(len(m.k) for m in memories)
        d = memories[0].k.shape[1]
        width = memories[0].v.shape[1]
        k = torch.zeros((len(memories), n, d), dtype=torch.float32)
        v = torch.zeros((len(memories), n, width), dtype=torch.float32)
        b = None if original else torch.full((len(memories), 1, n), -torch.inf, dtype=torch.float32)
        for h, m in enumerate(memories):
            lgt = len(m.k)
            if (
                m.k.shape[1] != d
                or m.v.shape[1] != width
                or original
                and (np.any(m.b != 0) or lgt != n)
                or numeric
                and lgt != n
            ):
                raise ValueError("Incompatible heads")
            k[h, :lgt] = torch.as_tensor(m.k, dtype=torch.float32)
            v[h, :lgt] = torch.as_tensor(m.v, dtype=torch.float32)
            if b is not None:
                b[h, 0, :lgt] = torch.as_tensor(m.b, dtype=torch.float32)
        if numeric:
            b = torch.exp(b - b.amax(dim=2, keepdim=True))
        return cls(k, v, b, numeric)

    def read(self, tensor):
        h, _, d = self.k.shape
        q = tensor.reshape(len(tensor), h, d).transpose(0, 1)
        if not self.numeric:
            mask = self.weights.unsqueeze(0) if self.weights is not None else None
            out = scaled_dot_product_attention(q[None], self.k[None], self.v[None], attn_mask=mask)[
                0
            ]
        else:
            x = torch.bmm(q, self.k.transpose(1, 2))
            a = (x.amax(2, keepdim=True) - x) * (1.0 / (32 * math.sqrt(d)))
            p = 1 - a * (1 - a * (0.5 - a * (1.0 / 6 - a / 24)))
            for _ in range(5):
                p = p / p.amax(2, keepdim=True)
                p = p * p
            p = p * self.weights
            out = torch.bmm(p / p.sum(2, keepdim=True), self.v)
        return out.transpose(0, 1).contiguous().view(len(tensor), -1)

    @torch.inference_mode()
    def __call__(self, tensor, block=256):
        if (
            block < 1
            or tensor.ndim != 2
            or len(tensor) == 0
            or tensor.shape[1] != self.k.shape[0] * self.k.shape[2]
            or tensor.dtype != torch.float32
        ):
            raise ValueError("Check queries or batch size")
        if len(tensor) <= block:
            return self.read(tensor)
        out = torch.empty((len(tensor), self.v.shape[0] * self.v.shape[2]), dtype=torch.float32)
        for i in range(0, len(tensor), block):
            out[i : i + block] = self.read(tensor[i : i + block])
        return out


def crossover(prepare, read, ref_prepare, ref_read, rows):
    """First integer number of requests with a weak saving under constant per-row costs."""
    if min(prepare, read, ref_prepare, ref_read) < 0 or rows <= 0:
        raise ValueError("Invalid clock")
    if read >= ref_read:
        return None
    return max(1, math.ceil((prepare - ref_prepare) * rows / (ref_read - read)))
