"""Add 10- and 11-bit residual fits and unequal-width product codes on the same news states."""

import json
import resource
from time import perf_counter as clock

import numpy as np
import torch
from qa_direct import choose
from qa_direct_fit import clusters
from surface_fit import CACHE, ROOT
from turn_neural import beam, reconstruction
from turn_neural_fit import BATCH, EPOCHS, FIT, Book
from turn_train import arrays, examples

from common import digest, save_json, verify

BANK = CACHE / "relation-static.npz"
SPEC = ROOT / "relation-static.json"
WIDTHS = {10: (5, 5), 11: (5, 6), 13: (4, 4, 5)}
SEED = 276030


def loaded():
    with np.load(verify(BANK, json.loads(SPEC.read_text())["sha256"]), allow_pickle=False) as t:
        return dict(t)


def unequal(x, basis, bits, rng):
    widths = WIDTHS[bits]
    count = len(widths)
    rot = basis[:, np.concatenate([np.arange(j, x.shape[1], count) for j in range(count)])]
    old = [None] * count
    log = []
    for i in range(8):
        blocks = np.array_split(x @ rot, count, axis=1)
        restored = []
        for j, part in enumerate(blocks):
            old[j] = clusters(part, 1 << widths[j], 10 if i == 0 else 3, rng, old[j])
            restored.append(old[j][choose(part, old[j])])
        y = np.column_stack(restored)
        u, _, vt = np.linalg.svd(x.T @ y, full_matrices=False)
        rot = u @ vt
        log.append(float(np.mean((x - y @ rot.T) ** 2)))
    out = {f"rot_at{bits}": rot}
    out.update({f"c_at{bits}_{j}": a for j, a in enumerate(old)})
    return out, log


def fit_neural(x, centers, residual, b):
    start = clock()
    scale = float(np.sqrt((x * x).mean()))
    t = torch.from_numpy(x / scale)
    net = Book(torch.as_tensor(centers / scale), torch.as_tensor(residual / scale))
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=0.00015)
    train = t[:FIT]
    best = np.inf
    log = []
    for epoch in range(EPOCHS + 1):
        if epoch:
            net.train()
            for idx in torch.randperm(len(train)).split(BATCH):
                coarse, total = net.error(train[idx])
                optimizer.zero_grad(set_to_none=True)
                (coarse + total).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
            scheduler.step()
        net.eval()
        with torch.no_grad():
            validation = float(
                np.mean([float(net.error(a)[1]) for a in t[FIT:].split(BATCH)]) * scale**2
            )
            log.append(validation)
            if validation < best:
                best = validation
                best_epoch = epoch
                state = {k: v.detach().numpy().copy() for k, v in net.state_dict().items()}
                state["scale"] = np.asarray(scale, dtype="f8")
        if epoch % 6 == 0:
            print(b, epoch, round(validation, 6), round(clock() - start, 1), flush=True)
    a, c = beam(x[FIT:], state)
    y = reconstruction(state, a, c)
    net.load_state_dict({k: torch.from_numpy(v) for k, v in state.items() if k != "scale"})
    with torch.no_grad():
        ref = net.decode(torch.from_numpy(a.copy()), torch.from_numpy(c.copy())).numpy() * scale
    np.testing.assert_allclose(y, ref, atol=2.0e-5, rtol=1.0e-5)
    info = dict(
        calibration=log,
        chosen=best_epoch,
        scale=scale,
        time_s=clock() - start,
        max_gap=float(np.max(np.abs(ref - y))),
        params=sum(w.numel() for w in net.parameters()),
        mse=float(np.mean((y - x[FIT:]) ** 2)),
    )
    return state, info


def main():
    start = clock()
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    p = arrays()
    x = examples() - p["mu"]
    body = {}
    log = dict(opq={}, residual={}, neural={})
    sub = x[rng.choice(len(x), 12288, replace=False)]
    for bits in WIDTHS:
        t = clock()
        a, curve = unequal(sub, p["basis"], bits, rng)
        body.update(a)
        log["opq"][bits] = dict(curve=curve, time_s=clock() - t, widths=list(WIDTHS[bits]))
        print("opq", bits, round(curve[-1], 5), round(clock() - t, 1), flush=True)
    for bits in (10, 11):
        t = clock()
        first = clusters(x, 128, 24, rng) if bits == 10 else p["coarse"]
        extra = x - first[choose(x, first)]
        second = clusters(extra, 8, 20, rng)
        err = extra - second[choose(extra, second)]
        body[f"first{bits}"] = first
        body[f"second{bits}"] = second
        log["residual"][bits] = dict(mse=float(np.mean(err**2)), time_s=clock() - t)
        state, info = fit_neural(x, first, second, bits)
        log["neural"][bits] = info
        body.update({f"{bits}_" + k: v for k, v in state.items()})
    np.savez(BANK, **body)
    save_json(
        SPEC,
        dict(
            seed=SEED,
            train=len(x),
            neural_train=FIT,
            cal=len(x) - FIT,
            opq_train=len(sub),
            sha256=digest(BANK),
            bytes=BANK.stat().st_size,
            **log,
            elapsed_s=clock() - start,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()
