"""A stopped or continuing flow over possible open and complete quotations."""

from dataclasses import dataclass

import numpy as np
import torch

from .native import extension


class Sum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, valid, many):
        if scores.device.type != "cpu" or scores.dtype != torch.float32:
            raise ValueError("CPU float32 activations required")
        z, deriv = extension("absence_scan").normalizer(
            scores.detach().contiguous().numpy(), valid.contiguous().numpy(), many
        )
        ctx.save_for_backward(torch.from_numpy(deriv))
        return torch.from_numpy(z).float()

    @staticmethod
    def backward(ctx, upstream):
        (g,) = ctx.saved_tensors
        return g * upstream[:, None, None], None, None


def nll(scores, valid, marked, objective):
    # The leading special token supplies a learned cost for each opening.
    if objective not in ("ends", "one", "many"):
        raise ValueError("Unknown segment model")
    delta = scores - scores[:, :1]
    if objective == "ends":
        all_ = valid.clone()
        all_[:, 0] = True
        logz = torch.logsumexp(delta.masked_fill(~all_[:, :, None], -torch.inf), dim=1).sum(dim=1)
    else:
        logz = Sum.apply(delta, valid, objective == "many")
    target = marked if objective == "many" else marked.cumsum(1).eq(1) & marked
    truth = (delta * target).sum(dim=(1, 2))
    return logz - truth


def unfold(links):
    i = len(links) - 1
    selected = []
    while i >= 0:
        if links[i] < 0:
            i -= 1
        else:
            x = int(links[i])
            if x > i:
                raise ValueError("Reversed quotation")
            selected.append((x, i))
            i = x - 1
    return tuple(reversed(selected))


def solve(scores, valid, fee=0.0):
    return extension("absence_scan").winners(
        np.ascontiguousarray(scores, dtype=np.float32),
        np.ascontiguousarray(valid, dtype=bool),
        float(fee),
    )


def locate(text, values, left, right):
    """Choose one exact occurrence, longest surface first, and prevent overlapping labels."""
    positions = {int(x): j for j, x in enumerate(left) if right[j] > x}
    ends = {int(y): i for i, y in enumerate(right) if y > left[i]}
    selected = []
    for phrase in sorted(set(values), key=lambda s: (-len(s), s)):
        if not phrase:
            return None
        a = text.find(phrase)
        while a >= 0:
            i, j = positions.get(a), ends.get(a + len(phrase))
            if (
                i is not None
                and j is not None
                and i <= j
                and all(j < u or v < i for u, v in selected)
            ):
                selected.append((i, j))
                break
            a = text.find(phrase, a + 1)
        if a < 0:
            return None
    return sorted(selected)


@dataclass
class Panel:
    data: dict

    @classmethod
    def load(cls, path):
        with np.load(path) as f:
            return cls({k: f[k] for k in f.files})

    def __post_init__(self):
        self.ptr = self.data["ptr"]
        self.length = np.diff(self.ptr)
        self.n = len(self.length)
        if self.ptr[0] or np.any(self.length == 0):
            raise ValueError("Invalid tensor offsets")

    def plan(self, seed, capacity=4096, train=True, maximum=128):
        order = np.argsort(self.length, kind="stable")
        if train:
            order = order[self.data["usable"][order]]
        spans = []
        j = len(order)
        while j:
            size = min(j, max(1, capacity // int(self.length[order[j - 1]])), maximum)
            spans.append(order[j - size : j])
            j -= size
        if train:
            np.random.default_rng(seed).shuffle(spans)
        return spans

    def bundle(self, rows):
        n = int(self.length[rows].max())
        idx = self.ptr[rows, None] + np.arange(n)
        mask = idx < self.ptr[rows + 1, None]
        idx[~mask] = 0

        def integer(field):
            return torch.from_numpy(np.where(mask, self.data[field][idx], 0).astype(np.int64))

        return (
            integer("ids"),
            integer("shape"),
            torch.from_numpy(self.data["role"][rows].astype(np.int64)),
            idx,
        )

    def training(self, rows):
        ids, shape, role, idx = self.bundle(rows)
        mark = torch.from_numpy(self.data["mark"][idx])
        visible = shape >= 3
        return ids, shape, role, visible, mark & visible[:, :, None]
