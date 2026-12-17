"""Backpropagate through the equilibrium by one symmetric adjoint solve."""

import torch
from torch.nn import functional as F

from .feather import solve


def calculation(m, c, u, weighted):
    return torch.from_numpy(solve(*(x.detach().numpy() for x in (m, c, u)), weighted))


class Equilibrium(torch.autograd.Function):
    @staticmethod
    def forward(ctx, m, c, u):
        z = calculation(m, c, u, True)
        ctx.save_for_backward(m, c, u, z)
        return z

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        m, c, u, z = ctx.saved_tensors
        v = calculation(m, c, grad, False)
        dm = ((u - z) * v).sum(-1)
        dc = -((z[:, 1:] - z[:, :-1]) * (v[:, 1:] - v[:, :-1])).sum(-1)
        return dm, F.pad(dc, (0, 0, 0, 1)), v * m.unsqueeze(-1)


def update(m, c, u):
    """One simultaneous update, using the same coefficients as the equilibrium."""
    edge = c[:, :-1]
    left = F.pad(edge, (0, 0, 1, 0))
    right = F.pad(edge, (0, 0, 0, 1))
    value = m[..., None] * u
    value = value + F.pad(edge[..., None] * u[:, :-1], (0, 0, 0, 0, 1, 0))
    value = value + F.pad(edge[..., None] * u[:, 1:], (0, 0, 0, 0, 0, 1))
    return value / (m + left + right).unsqueeze(-1)
