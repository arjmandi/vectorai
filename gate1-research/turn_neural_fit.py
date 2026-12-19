"""Calibrate small QINCo2-style conditional residual networks on contextual states."""

import json
import resource
from time import perf_counter as clock

import numpy as np
import torch
from surface_fit import CACHE, ROOT
from torch import nn
from turn_neural import BLOCKS, HIDDEN, WIDTH, beam, reconstruction
from turn_train import RATES, arrays, examples

from common import digest, save_json, verify

SPEC = ROOT / "turn-neural.json"
EPOCHS = 24
BATCH = 512
WIDTH_TRAIN = 2
PRE_TRAIN = 6
FIT = 30720


def path(bits):
    return CACHE / f"turn-net-{bits}.npz"


def loaded(bits):
    meta = json.loads(SPEC.read_text())["rates"][str(bits)]
    with np.load(verify(path(bits), meta["sha256"]), allow_pickle=False) as t:
        return dict(t)


def propose(x, c, k):
    d = c.square().sum(-1) - 2 * (x @ c.T)
    return torch.topk(d, k, dim=-1, largest=False).indices


class Book(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.first = nn.Parameter(a.clone())
        self.second = nn.Parameter(b.clone())
        d = a.shape[1]
        self.embed = nn.Linear(d, WIDTH, bias=False)
        self.joint = nn.Linear(WIDTH + d, WIDTH)
        self.up = nn.ModuleList(nn.Linear(WIDTH, HIDDEN, bias=False) for _ in range(BLOCKS))
        self.down = nn.ModuleList(nn.Linear(HIDDEN, WIDTH, bias=False) for _ in range(BLOCKS))
        self.out = nn.Linear(WIDTH, d, bias=False)
        nn.init.zeros_(self.out.weight)

    def decode(self, i, j):
        a, b = self.first[i], self.second[j]
        z = self.embed(b)
        v = z + self.joint(torch.cat((z, a), dim=-1))
        for up, down in zip(self.up, self.down, strict=True):
            v = v + down(torch.relu(up(v)))
        return a + b + self.out(v)

    @torch.no_grad()
    def assign(self, x):
        top = propose(x, self.first, WIDTH_TRAIN)
        cand = propose(x[:, None, :] - self.first[top], self.second, PRE_TRAIN)
        a = top[:, :, None].expand_as(cand).reshape(len(x), -1)
        b = cand.reshape(len(x), -1)
        z = self.decode(a.flatten(), b.flatten()).reshape(len(x), -1, x.shape[1])
        best = (z - x[:, None, :]).square().sum(2).argmin(1)
        idx = torch.arange(len(x)), best
        return a[idx], b[idx]

    def error(self, x):
        i, j = self.assign(x)
        first = (self.first[i] - x).square().mean()
        total = (self.decode(i, j) - x).square().mean()
        return first, total


def fit(x, scale, p, bits):
    t = clock()
    book = Book(torch.as_tensor(p["coarse"] / scale), torch.as_tensor(p[f"second{bits}"] / scale))
    opt = torch.optim.AdamW(book.parameters(), lr=0.002, weight_decay=0.001)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.00015)
    train, cal = x[:FIT], x[FIT:]
    best = np.inf
    recorded = []
    for epoch in range(EPOCHS + 1):
        if epoch:
            book.train()
            for idx in torch.randperm(len(train)).split(BATCH):
                coarse, total = book.error(train[idx])
                opt.zero_grad(set_to_none=True)
                (coarse + total).backward()
                torch.nn.utils.clip_grad_norm_(book.parameters(), 1.0)
                opt.step()
            decay.step()
        book.eval()
        with torch.no_grad():
            losses = (
                np.array([[float(v) for v in book.error(z)] for z in cal.split(BATCH)]) * scale**2
            )
            e1, e2 = losses.mean(0)
            recorded.append(dict(epoch=epoch, early=e1, full=e2, s=clock() - t))
            if e2 < best:
                best = e2
                chosen = epoch
                state = {k: v.detach().numpy().copy() for k, v in book.state_dict().items()}
                state["scale"] = np.asarray(scale, dtype="f8")
            if epoch % 4 == 0:
                print(bits, epoch, round(e2, 6), round(clock() - t, 1), flush=True)
    np.savez(path(bits), **state)
    chosen_cal = cal.numpy() * scale
    a, b = beam(chosen_cal, state)
    target = reconstruction(state, a, b)
    mse = float(np.mean((chosen_cal - target) ** 2))
    book.load_state_dict({k: torch.from_numpy(v) for k, v in state.items() if k != "scale"})
    with torch.no_grad():
        other = book.decode(torch.from_numpy(a.copy()), torch.from_numpy(b.copy())).numpy() * scale
    diff = np.max(np.abs(target - other))
    np.testing.assert_allclose(target, other, atol=2.0e-5, rtol=1.0e-5)
    return dict(
        bits=bits,
        params=sum(v.numel() for v in book.parameters()),
        validation=recorded,
        chosen=chosen,
        mse=mse,
        max_gap=float(diff),
        bytes=path(bits).stat().st_size,
        sha256=digest(path(bits)),
        elapsed_s=clock() - t,
    )


def main():
    start = clock()
    p = arrays()
    x = examples() - p["mu"]
    scale = float(np.sqrt((x * x).mean()))
    x = torch.from_numpy(x / scale)
    torch.manual_seed(578032)
    records = {str(bits): fit(x, scale, p, bits) for bits in RATES}
    save_json(
        SPEC,
        dict(
            rates=records,
            trained=FIT,
            calibration=len(x) - FIT,
            all_centroid_training=len(x),
            scale=scale,
            time_s=clock() - start,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()
