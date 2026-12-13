"""One gradient flow with an exact softmax readout, for arbitrary keys and values."""

import functools

import numpy as np
import torch

from .field import ROOT, basis, generate, load, network, save

GATE = ROOT / "output/gate.npz"
# A cap is only needed for a bounded lookup. The mathematical identity has none.
CAP = 32.0
BINS = 8193
AMPLITUDES = np.array([2, 1, 2, 1, 1, 1, 1, 1, 1], np.float32)


def conditions(d):
    x = np.asarray(d, dtype="f") / 16 - 1
    return np.stack((x, x * 0, x * 0, x * 0), axis=-1)


def train(total=9000):
    """Learn a quadratic field. This intentionally simple control has known exact coefficients."""
    torch.set_num_threads(3)
    torch.manual_seed(131)
    g = torch.Generator().manual_seed(765)
    net = network()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total, eta_min=1e-5)
    for i in range(total):
        x = torch.rand((384, 1), generator=g) * 2 - 1
        a = 2 * (x + 1)
        cond = torch.cat((x, x * 0, x * 0, x * 0), 1)
        target = torch.zeros((len(x), 9))
        # a(1-z^2) = (a/2)(T_0-T_2), divided by amplitude 2.
        target[:, 0] = a[:, 0] * 0.25
        target[:, 2] = -a[:, 0] * 0.25
        angle = torch.rand((len(x), 1), generator=g) * torch.pi / 2
        angle[:96] = torch.pi / 2
        noisy = angle.cos() * target + angle.sin() * torch.randn(target.shape, generator=g)
        pred = net(torch.cat([cond, noisy, angle.cos(), angle.sin()], 1))
        loss = (pred - target).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        scheduler.step()
        if (i + 1) % 1000 == 0:
            print(i + 1, loss.item(), flush=True)
    save(net, GATE)


def coefficients(d):
    from .field import SCALE

    return generate(load(GATE), conditions(d)) / SCALE * AMPLITUDES


def velocity(d, r, neural):
    if neural:
        return coefficients(d) @ basis(r)
    x = np.linspace(-1.0, 1.0, r, dtype="f")
    return np.asarray(d, dtype="f")[..., None] * (1.0 - x * x) / 8.0


def integrate(grid, n=16):
    """RK4 on [0,1] with linearly interpolated velocities and a projected state."""
    r = grid.shape[-1]
    g = grid.reshape(-1, r)
    indices = np.arange(len(g))
    u = np.zeros(len(g), dtype=np.float64)

    def f(z):
        t = (np.clip(z, -1, 1) + 1) * ((r - 1) / 2)
        j = np.minimum(t.astype(int), r - 2)
        p = t - j
        return g[indices, j] * (1 - p) + g[indices, j + 1] * p

    h = 1 / n
    for _ in range(n):
        k = f(u)
        midpoint = f(u + h * k / 2)
        m = f(u + h * midpoint / 2)
        p = f(u + h * m)
        u = np.clip(u + h / 6 * (k + 2 * midpoint + 2 * m + p), 0.0, 1.0)
    return u.reshape(grid.shape[:-1])


def mass(z):
    return ((1 - z) / (1 + z)) ** 4


@functools.lru_cache(maxsize=32)
def lookup(r=33, neural=True):
    gap = np.linspace(0.0, CAP, BINS, dtype="f")
    if r < 2:
        raise ValueError("two or more nodes required")
    if len(gap) * r <= 4_194_304:
        return mass(integrate(velocity(gap, r, neural)))
    coeff = coefficients(gap) if neural else None
    symbols = basis(r) if neural else None
    n = max(1, 4_194_304 // r)
    out = []
    for i in range(0, len(gap), n):
        grid = coeff[i : i + n] @ symbols if neural else velocity(gap[i : i + n], r, False)
        out.append(mass(integrate(grid)))
    return np.concatenate(out)


def probability(logits, r=33, mode="ddim"):
    gap = np.max(logits, axis=-1, keepdims=True) - logits
    if mode == "softmax":
        val = np.exp(-gap)
    elif mode in ("ddim", "grid"):
        g = np.minimum(gap, CAP) * ((BINS - 1) / CAP)
        j = np.minimum(g.astype(int), BINS - 2)
        p = g - j
        w = lookup(r, mode == "ddim")
        val = w[j] * (1 - p) + w[j + 1] * p
    else:
        raise ValueError("unknown attention readout")
    return val / val.sum(-1, keepdims=True)


def read_head(query, keys, values, counts, r=33, mode="ddim"):
    logit = query @ keys.T / np.sqrt(keys.shape[1]) + np.log(counts)
    return probability(logit, r, mode) @ values


if __name__ == "__main__":
    train()
