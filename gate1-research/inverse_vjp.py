"""First-order proposals from a frozen contextual encoder. No parameter training."""

import numpy as np
from surface_public import DEPTH, FIRST, LAST, WINDOW, D


def differentiable(net, x, depth=DEPTH):
    """Match the reference's position and masking convention for one batch."""
    import torch

    if x.ndim != 2 or x.shape[1] != D or not 1 <= len(x) <= 8 * WINDOW:
        raise ValueError("Nonempty batch of at most eight windows required")
    n = len(x)
    w = net.embeddings.word_embeddings.weight.detach()
    width = min(WINDOW, n)
    batch = (n + width - 1) // width
    ix = torch.arange(n)
    v = w[1].expand(batch, width + 2, D).clone()
    v[:, 0] = w[0]
    v[ix // width, 1 + ix % width] = x
    sizes = torch.tensor([width] * (batch - 1) + [n - (batch - 1) * width])
    v[torch.arange(batch), sizes + 1] = w[2]
    pad = torch.arange(width + 2)[None, :] >= sizes[:, None] + 2
    mask = pad[:, None, None, :].to(v.dtype) * torch.finfo(v.dtype).min
    pos = (2 + torch.arange(width + 2)[None, :]).expand(batch, -1).masked_fill(pad, 1)
    h = net.embeddings(inputs_embeds=v, position_ids=pos)
    for layer in net.encoder.layer[:depth]:
        h = layer(h, attention_mask=mask)[0]
    return h[:, 1:-1].reshape(-1, D)[:n].contiguous()


def adjoint(model, x, h):
    """J^T (target - reconstruction). Do not compute or retain model weight gradients."""
    import torch

    if not len(x) or x.shape != h.shape or model.training:
        raise ValueError("Invalid input or model")
    updates = []
    y = []
    for j in range(0, len(x), 8 * WINDOW):
        rows = slice(j, j + 8 * WINDOW)
        z = torch.tensor(x[rows], dtype=torch.float32, requires_grad=True)
        a = differentiable(model.roberta, z)
        r = torch.as_tensor(h[rows]) - a.detach()
        (g,) = torch.autograd.grad(a, z, grad_outputs=r)
        updates.append(g.detach().numpy())
        y.append(a.detach().numpy())
    return np.concatenate(updates), np.concatenate(y)


def candidate_scores(x, v, g):
    """Cosine with every nonzero displacement from the current proposal."""
    if len(x) != len(g) or v.shape[1] != x.shape[1]:
        raise ValueError("Shape mismatch")
    numerator = g @ v.T - (g * x).sum(1, keepdims=True)
    dist = (x * x).sum(1, keepdims=True) + (v * v).sum(1)[None, :] - 2 * (x @ v.T)
    den = np.sqrt(np.maximum(0, dist)) * np.linalg.norm(g, axis=1, keepdims=True)
    return np.divide(numerator, den, out=np.full_like(numerator, -np.inf), where=den > 1e-10)


def best_changes(v, idx, g, rows, k=8):
    if not 1 <= k < LAST - FIRST or (idx < FIRST).any() or (idx >= LAST).any():
        raise ValueError("Public direction missing")
    out = []
    for j in range(0, len(rows), 32):
        r = rows[j : j + 32]
        scores = candidate_scores(v[idx[r]], v[FIRST:LAST], g[r])
        scores[np.arange(len(r)), idx[r] - FIRST] = -np.inf
        order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        out.append(order + FIRST)
    return np.concatenate(out) if out else np.empty((0, k), int)
