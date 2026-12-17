"""Question and passage potentials with a small Schur complement at the question."""

import torch
from torch.nn import functional as F

from .feather_torch import Equilibrium, calculation


def gather(h, z):
    """H^T z, using public layout [batch, position, group, coordinate]."""
    return (h.permute(0, 2, 3, 1) @ z.transpose(1, 2)).transpose(1, 2)


def send(h, s):
    return (h.transpose(1, 2) @ s.transpose(1, 2)).transpose(1, 2)


def block(h, w, degree):
    # One small SPD matrix per group. Symmetrize only to remove roundoff.
    raw = gather(h, w).transpose(1, 2)
    return torch.diag_embed(degree.transpose(1, 2)) - 0.5 * (raw + raw.transpose(2, 3))


def respond(chol, rhs):
    return torch.cholesky_solve(rhs.transpose(1, 2), chol).transpose(1, 2)


def validate(m, c, u, n, v, h):
    b, t, g, d = u.shape
    q = n.size(1)
    if (
        m.shape != c.shape
        or m.shape != (b, t, g)
        or n.shape != (b, q, g)
        or v.shape != (b, q, g, d)
        or h.shape != (b, t, g, q)
        or min(b, t, q, g, d) <= 0
        or m.dtype not in (torch.float32, torch.float64)
        or any(x.dtype != m.dtype or x.device.type != "cpu" for x in (m, c, u, n, v, h))
    ):
        raise ValueError("Incompatible question and passage layouts")
    if (
        not torch.all(m > 0)
        or not torch.all(n > 0)
        or not torch.all(c >= 0)
        or c[:, -1].any()
        or not torch.all(h >= 0)
        or not all(torch.isfinite(x).all() for x in (m, c, u, n, v, h))
    ):
        raise ValueError("Expected finite signals, positive anchors and nonnegative valid links")


def dot_rows(x, y):
    return (x.transpose(1, 2) @ y.permute(0, 2, 3, 1)).transpose(1, 2)


def cross(z, s, a, b):
    """Dot products of differences, avoiding a [batch,t,g,q,d] array."""
    return (
        dot_rows(a, s)
        + dot_rows(z, b)
        - (a * z).sum(-1, keepdim=True)
        - (b * s).sum(-1).transpose(1, 2).unsqueeze(1)
    )


class Coupled(torch.autograd.Function):
    """Assumes valid structural coefficients produced by the network."""

    @staticmethod
    def forward(ctx, m, c, u, n, v, h):
        mass = m + h.sum(-1)
        rhs = torch.cat([m[..., None] * u, h], dim=-1)
        joined = calculation(mass, c, rhs, False)
        base, w = joined.split([u.size(-1), h.size(-1)], -1)
        chol = torch.linalg.cholesky(block(h, w, n + h.sum(1).transpose(1, 2)))
        s = respond(chol, n[..., None] * v + gather(h, base))
        z = base + send(w, s)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(m, c, u, n, v, h, mass, joined, chol, s, z)
        return z, s

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dz, ds):
        m, c, u, n, v, h, mass, joined, chol, s, z = ctx.saved_tensors
        w = joined[..., u.size(-1) :]
        if dz is None and ds is None:
            return (None,) * 6
        if dz is None:
            b = respond(chol, ds)
            a = send(w, b)
        else:
            base = calculation(mass, c, dz, False)
            rhs = gather(h, base)
            b = respond(chol, rhs if ds is None else rhs + ds)
            a = base + send(w, b)
        dm = ((u - z) * a).sum(-1)
        dn = ((v - s) * b).sum(-1)
        dc = -((z[:, 1:] - z[:, :-1]) * (a[:, 1:] - a[:, :-1])).sum(-1)
        dh = cross(z, s, a, b)
        return dm, F.pad(dc, (0, 0, 0, 1)), a * m[..., None], dn, b * n[..., None], dh


def exchange(m, c, u, n, v, h, times=1):
    """Alternating best responses. Each passage update solves the path exactly."""
    if type(times) is not int or times <= 0:
        raise ValueError("Positive number of exchanges required")
    mass = (m + h.sum(-1))[..., None]
    degree = (n + h.sum(1).transpose(1, 2))[..., None]
    x, y = m[..., None] * u, n[..., None] * v
    z = u
    for _ in range(times):
        s = (y + gather(h, z)) / degree
        z = Equilibrium.apply(mass.squeeze(-1), c, (x + send(h, s)) / mass)
    return z, s


def gradients(m, c, u, n, v, h, z, s):
    """Gradient of the energy, also the residual in the equilibrium equations."""
    gz = (m + h.sum(-1))[..., None] * z - m[..., None] * u - send(h, s)
    gs = (n + h.sum(1).transpose(1, 2))[..., None] * s - n[..., None] * v - gather(h, z)
    current = c[:, :-1, :, None] * (z[:, :-1] - z[:, 1:])
    gz[:, :-1] += current
    gz[:, 1:] -= current
    return gz, gs


def error_bound(m, n, gz, gs):
    """In exact arithmetic, a componentwise absolute error bound per group."""
    return torch.maximum(
        (gz.abs() / m[..., None]).amax(dim=1), (gs.abs() / n[..., None]).amax(dim=1)
    )


def contraction(m, n, h):
    path = h.sum(-1)
    query = h.sum(1).transpose(1, 2)
    return (path / (m + path)).amax(1) * (query / (n + query)).amax(1)


def operator(m, c, n, h):
    """Dense matrix for small independent tests."""
    t = m.size(1)
    if t + n.size(1) > 512:
        raise ValueError("Dense reference is for small problems only")
    incidence = torch.eye(t, dtype=m.dtype).diff(dim=0)
    lap = incidence.T @ (c[:, :-1].transpose(1, 2).unsqueeze(-1) * incidence)
    top = torch.diag_embed((m + h.sum(-1)).transpose(1, 2)) + lap
    lower = torch.diag_embed(n.transpose(1, 2) + h.sum(1))
    off = -h.transpose(1, 2)
    return torch.cat([torch.cat([top, off], -1), torch.cat([off.transpose(-1, -2), lower], -1)], -2)


def dense(m, c, u, n, v, h):
    validate(m, c, u, n, v, h)
    joined = operator(m, c, n, h)
    rhs = torch.cat([m[..., None] * u, n[..., None] * v], 1)
    out = torch.linalg.solve(joined, rhs.transpose(1, 2)).transpose(1, 2)
    return out.split([m.size(1), n.size(1)], 1)
