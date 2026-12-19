"""One query-conditioned gradient generator shared by all books and both channels."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "output" / "operator.npz"
WEIGHTS = np.array([0.70, 0.10, 0.10, 0.10], np.float32)
RHO = 0.45
ORDER = 9
WIDTH = 64
# Cosine nodes, discrete interpolation matrix and equation parameter scaling
ANGLES = np.pi * (np.arange(ORDER) + 0.5) / ORDER
NODES = np.cos(ANGLES).astype(np.float32)
TRANSFORM = (np.cos(ANGLES[:, None] * np.arange(ORDER)) * 2 / ORDER).astype(np.float32)
TRANSFORM[:, 0] *= 0.5
SCALE = np.array([1.0, 0.55, 0.09, 0.04, 0.008, 0.002, 0.001, 0.001, 0.001], np.float32)


def analytic(params, x):
    """Exact velocity at an array of states broadcast over the leading params axes."""
    ans = -x
    for j, w in enumerate(WEIGHTS):
        ans = ans + w * np.tanh(params[..., j] + RHO * x)
    return ans


def exact_coeff(params):
    return analytic(params[..., None, :], NODES) @ TRANSFORM


def exact_root(params, iters=24):
    z = np.zeros(params.shape[:-1], dtype=np.float32)
    for _ in range(iters):
        z = z + analytic(params, z)
    return z


def network():
    return nn.Sequential(
        nn.Linear(4 + ORDER + 2, WIDTH),
        nn.SiLU(),
        nn.Linear(WIDTH, WIDTH),
        nn.SiLU(),
        nn.Linear(WIDTH, WIDTH),
        nn.SiLU(),
        nn.Linear(WIDTH, ORDER),
    )


def data(n, g):
    # The 4 inputs are equation biases for a location, its neighbours and a related item.
    b = torch.rand((n, 4), generator=g) * 5 - 2.5
    noise = torch.randn((n, 4), generator=g) * 0.7
    mask = torch.rand((n, 1), generator=g)
    b = torch.where(mask < 0.4, torch.clamp(noise + b[:, :1], -2.5, 2.5), b)
    b = torch.where(mask > 0.85, torch.sign(b), b)
    z = torch.from_numpy(NODES)
    y = (torch.tanh(b[:, None, :] + RHO * z[None, :, None]) * torch.from_numpy(WEIGHTS)).sum(2) - z
    return b, (y @ torch.from_numpy(TRANSFORM)) / torch.from_numpy(SCALE)


def diffuse(model, params, steps=4, seed=965):
    """DDIM with a cosine variance schedule, x0-prediction and eta zero."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn((len(params), ORDER), generator=gen)
    times = torch.linspace(torch.pi / 2, 0, steps + 1)
    for u, v in zip(times[:-1], times[1:], strict=True):
        a, b = torch.cos(u), torch.sin(u)
        cond = torch.stack((a, b)).expand(len(x), 2)
        clean = model(torch.cat([params, x, cond], 1))
        eps = (x - a * clean) / b
        x = torch.cos(v) * clean + torch.sin(v) * eps
    return x * torch.from_numpy(SCALE)


def save(model, path=MODEL):
    np.savez(path, **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})


def load(path=MODEL):
    model = network()
    with np.load(path, allow_pickle=False) as z:
        model.load_state_dict({k: torch.from_numpy(v) for k, v in z.items()})
    return model.eval()


@torch.inference_mode()
def generate(model, params, steps=4, seed=965, batch=32768):
    shape = params.shape[:-1]
    p = torch.from_numpy(np.ascontiguousarray(params, dtype=np.float32).reshape(-1, 4))
    return np.concatenate(
        [diffuse(model, v, steps, seed + i).numpy() for i, v in enumerate(p.split(batch))]
    ).reshape(*shape, ORDER)


def basis(r):
    if r < 2:
        raise ValueError("two or more samples needed")
    return (
        np.polynomial.chebyshev.chebvander(np.linspace(-1, 1, r), ORDER - 1)
        .astype(np.float32)
        .T.copy()
    )


def solve_grid(grid, nsteps=16):
    """Integrate z'=F(z) by unit steps, interpolating the field each time."""
    r = grid.shape[-1]
    d = grid.reshape(-1, r)
    z = np.zeros(len(d), dtype=np.float32)
    rows = np.arange(len(d))
    for _ in range(nsteps):
        t = (z + 1) * ((r - 1) / 2)
        left = np.minimum(t.astype(np.int32), r - 2)
        frac = t - left
        vel = (1 - frac) * d[rows, left] + frac * d[rows, left + 1]
        z = np.clip(z + vel, -1, 1).astype(np.float32)
    return z.reshape(grid.shape[:-1])


def neural_root(model, params, r=33, steps=4, seed=965, nsteps=16):
    coeff = generate(model, params, steps, seed)
    B = basis(r)
    if coeff.size // ORDER * r <= 4_194_304:
        return solve_grid(coeff @ B, nsteps)
    block = max(1, 4_194_304 // r)
    curves = coeff.reshape(-1, ORDER)
    return np.concatenate(
        [solve_grid(curves[i : i + block] @ B, nsteps) for i in range(0, len(curves), block)]
    ).reshape(coeff.shape[:-1])


@torch.inference_mode()
def regress(model, params):
    p = torch.from_numpy(np.ascontiguousarray(params, dtype=np.float32).reshape(-1, 4))
    x = torch.zeros((len(p), ORDER + 2))
    return (
        (model(torch.cat([p, x], dim=1)) * torch.from_numpy(SCALE))
        .numpy()
        .reshape(*params.shape[:-1], ORDER)
    )


def train(total=24000, regression=False):
    torch.manual_seed(103)
    torch.set_num_threads(3)
    g = torch.Generator().manual_seed(765)
    model = network()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total, eta_min=2e-5)
    valid, _ = data(4096, torch.Generator().manual_seed(7001))
    v = valid.numpy()
    ref = exact_root(v)
    best = float("inf")
    for i in range(total):
        b, target = data(384, g)
        angle = torch.rand((len(b), 1), generator=g) * torch.pi / 2
        angle[:96] = torch.pi / 2
        a, s = angle.cos(), angle.sin()
        x = a * target + s * torch.randn(target.shape, generator=g)
        inp = torch.cat((b, x, a, s), dim=1)
        if regression:
            inp[:, 4:] = 0
        pred = model(inp)
        loss = (((pred - target) ** 2) * torch.tensor([5, 4, 1, 1, 0.5, 0.5, 0.1, 0.1, 0.1])).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        scheduler.step()
        if (i + 1) % 1000 == 0 or i == 0:
            rec = solve_grid(regress(model, v) @ basis(33)) if regression else neural_root(model, v)
            err = abs(rec - ref)
            print(i + 1, loss.item(), err.mean(), np.quantile(err, 0.99), err.max(), flush=True)
            if err.mean() < best:
                save(model, ROOT / "output" / "regression.npz" if regression else MODEL)
                best = float(err.mean())


if __name__ == "__main__":
    train()
