"""Learn bounded Bernstein fields from independent conditional-expectation labels."""

import json
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn.functional import silu

from src.brush import MODELS, SEEDS, Artist, basis, features, teachings

from .brush_labels import CACHE, DEST
from .common import write
from .forum_index import DEV


class Field(nn.Module):
    def __init__(self, width, inner, pool):
        super().__init__()
        self.context = nn.Linear(pool, 32) if pool else None
        self.first = nn.Linear(inner + (32 if pool else 0), 48)
        self.second = nn.Linear(48, 48)
        self.head = nn.Linear(48, width)
        nn.init.constant_(self.head.bias, -1.6)

    def forward(self, mass, position, pooled):
        if self.context is not None:
            b = silu(self.context(pooled))[:, None, :].expand(-1, position.shape[1], -1)
            position = torch.cat([position, b], dim=-1)
        h = silu(self.first(position))
        h = silu(self.second(h))
        return torch.sigmoid(self.head(h)) * mass[..., None]


def samples():
    pairs = []
    for task in (*DEV, "artificial"):
        with np.load(CACHE / f"{task}.npz") as f:
            pairs.append(tuple(f[k] for k in ("p", "g", "y", "held")))
    p, g, y, h = (np.concatenate(col) for col in zip(*pairs, strict=True))
    assert np.isfinite(g).all() and len(p) == 4292
    return p, g, y, h


def train(key, seed, data, pilot):
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    p, g, y, held = data
    learn = np.flatnonzero(~held)
    valid = np.flatnonzero(held)
    mass, local, glob = features(p, key == "isolated")
    field = MODELS[key] > 1
    t = teachings()[0]
    b = torch.from_numpy(basis(t, MODELS[key]).T.astype("f"))
    arrays = tuple(torch.from_numpy(x.astype("f")) for x in (mass, local, glob))
    target = torch.from_numpy(g.transpose(0, 2, 1).astype("f"))
    value = torch.from_numpy(y.astype("f"))
    net = Field(MODELS[key], local.shape[-1], glob.shape[-1])
    fit = torch.optim.AdamW(net.parameters(), lr=0.003)
    epochs = 2 if pilot else 120
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(fit, T_max=epochs)
    best = np.inf
    scores = []
    saved = None
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        ids = generator.permutation(learn)
        net.train()
        for i in range(0, len(ids), 128):
            rows = ids[i : i + 128]
            x = tuple(v[rows] for v in arrays)
            hidden = net(*x)
            avg = hidden.mean(2)
            # Absolute rates matter. Extra loss on small priors prevents domination
            # by a small number of virtually certain answers.
            weight = 1 / (0.02 + x[0])
            errors = (avg - value[rows]).square()
            if field:
                errors = 0.5 * (errors + ((hidden @ b) - target[rows]).square().mean(2))
            loss = 1000 * (weight * errors).mean()
            fit.zero_grad(set_to_none=True)
            loss.backward()
            fit.step()
        scheduler.step()
        with torch.inference_mode():
            net.eval()
            u = net(*(v[valid] for v in arrays))
            err = (u.mean(2) - value[valid]).square().mean().sqrt().item()
            gradient = ((u @ b) - target[valid]).square().mean().sqrt().item() if field else np.nan
            criterion = 0.5 * (gradient + err) if field else err
            row = dict(
                model=key,
                seed=seed,
                epoch=epoch,
                learn=len(learn),
                held=len(valid),
                derivative=gradient,
                integral=err,
                criterion=criterion,
                seconds=time.perf_counter() - start,
            )
            scores.append(row)
            if criterion < best:
                best = criterion
                saved = (
                    {k: v.numpy().copy() for k, v in net.state_dict().items()},
                    u.numpy().copy(),
                    row,
                )
        if epoch % 20 == 0 or epoch == epochs:
            print(
                key,
                seed,
                epoch,
                round(criterion, 7),
                round(best, 7),
                round(row["seconds"], 1),
                flush=True,
            )
    state, check, record = saved
    independent = Artist(key, state).draw(p[valid])
    drift = np.max(abs(independent.rates - check))
    if drift > 1e-5:
        raise ArithmeticError("Export changed scores")
    metrics = dict(
        record,
        parameters=sum(a.size for a in state.values()),
        total_s=time.perf_counter() - start,
        export_drift=drift,
    )
    return state, scores, metrics


def run(cmd):
    if cmd not in ("pilot", "fit"):
        raise ValueError(cmd)
    pilot = cmd == "pilot"
    if not pilot:
        DEST.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    data = samples()
    p, g, y, h = data
    scalar = y[~h].sum() / p[~h, :-1].sum()
    epochs = []
    seeds = []
    chosen = {"mean_rate": float(scalar)}
    for k in MODELS:
        best = np.inf
        pick = None
        for seed in SEEDS[:1] if pilot else SEEDS:
            state, rows, item = train(k, seed, data, pilot)
            epochs.extend(rows)
            seeds.append(item)
            if item["criterion"] < best:
                best = item["criterion"]
                pick = (state, item)
        state, row = pick
        if not pilot:
            path = DEST / (k + ".npz")
            np.savez(path, **state)
            chosen[k] = {key: row[key] for key in ("seed", "epoch", "criterion", "parameters")}
            chosen[k]["bytes"] = path.stat().st_size
            write("brush_epochs", epochs)
            write("brush_fit", seeds)
    if not pilot:
        (DEST / "methods.json").write_text(
            json.dumps(chosen, sort_keys=True, indent=2, allow_nan=False) + "\n"
        )
    print(chosen, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
