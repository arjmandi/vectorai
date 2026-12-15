"""Control for output size by training two identical networks on different path information."""

import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from src.brush import PROBE, WIDTH, Artist, artificial, basis, features, teachings
from src.data import RESULTS
from src.review_gradient import evaluate

from .access_eval import load
from .brush_fit import Field, samples
from .brush_labels import CACHE, DEST
from .common import write

PAIRS = (131, 431, 331, 631, 831, 1031, 1231, 1431, 1631, 1831, 2031, 2231)
ARMS = ("derivative", "average")
OUT = DEST.parent / "matched"
NEW = {"fresh": 2503, "difficult": 2539}


def more():
    net, _ = load()
    a, b = net.off[0], net.on[0]
    rows = []
    for name, seed in NEW.items():
        p = artificial(1024, name == "difficult", seed)
        t, w = teachings()
        pts = np.r_[t, PROBE]
        start = time.perf_counter()
        v, g = evaluate(p, a, b, np.broadcast_to(pts[:, None], (len(pts), WIDTH)))
        y = np.einsum("ntm,t->nm", g[:, : len(t)], w)
        seconds = time.perf_counter() - start
        drift = np.max(abs(y.sum(1) - (v[:, len(t) - 1] - v[:, 0])))
        if drift > 1e-10 or np.min(g) < -1e-10 or np.max(g - p[:, None, :-1]) > 1e-10:
            raise ArithmeticError("Inconsistent exact derivative")
        np.savez(
            CACHE / f"{name}.npz",
            p=p,
            g=g[:, : len(t)],
            y=y,
            probe=g[:, len(t) :],
            v=v[:, : len(t)],
            other=v[:, len(t) :],
        )
        rows.append(dict(name=name, seed=seed, n=len(p), seconds=seconds, drift=drift))
        print(rows[-1], flush=True)
    write("brush_matched_labels", rows)


def paired(data, seed, arm, pilot):
    if arm not in ARMS:
        raise ValueError(arm)
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    p, g, y, held = data
    valid = np.flatnonzero(held)
    train = np.flatnonzero(~held)
    mass, local, glob = features(p)
    b = torch.from_numpy(basis(teachings()[0], WIDTH).T.astype("f"))
    arrays = tuple(torch.from_numpy(x.astype("f")) for x in (mass, local, glob))
    dy = torch.from_numpy(g.transpose(0, 2, 1).astype("f"))
    value = torch.from_numpy(y.astype("f"))
    net = Field(WIDTH, local.shape[-1], glob.shape[-1])
    fit = torch.optim.AdamW(net.parameters(), lr=0.003)
    epochs = 2 if pilot else 120
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(fit, T_max=epochs)
    best = np.inf
    display = []
    reference = np.inf
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        ids = generator.permutation(train)
        net.train()
        for i in range(0, len(ids), 128):
            rows = ids[i : i + 128]
            x = tuple(v[rows] for v in arrays)
            hidden = net(*x)
            weight = 1 / (0.02 + x[0])
            errors = (hidden.mean(2) - value[rows]).square()
            if arm == "derivative":
                errors = 0.5 * (errors + ((hidden @ b) - dy[rows]).square().mean(2))
            loss = 1000 * (weight * errors).mean()
            fit.zero_grad(set_to_none=True)
            loss.backward()
            fit.step()
        scheduler.step()
        with torch.inference_mode():
            net.eval()
            u = net(*(v[valid] for v in arrays))
            err = (u.mean(2) - value[valid]).square().mean().sqrt().item()
            gradient = ((u @ b) - dy[valid]).square().mean().sqrt().item()
            criterion = (gradient + err) / 2
            row = dict(
                model=arm,
                seed=seed,
                epoch=epoch,
                learn=len(train),
                held=len(valid),
                derivative=gradient,
                integral=err,
                joint=criterion,
                seconds=time.perf_counter() - start,
            )
            display.append(row)
            if err < best:
                best = err
                saved = (
                    {k: v.numpy().copy() for k, v in net.state_dict().items()},
                    u.numpy().copy(),
                    row,
                )
            if criterion < reference:
                reference = criterion
                joint = {k: v.numpy().copy() for k, v in net.state_dict().items()}
                joint_epoch = epoch
    params, actual, rec = saved
    prediction = Artist("field", params).draw(p[valid]).rates
    drift = np.max(abs(prediction - actual))
    n = sum(v.size for v in params.values())
    if drift > 1e-5 or n != 6992:
        raise ArithmeticError("Mismatched parameters")
    diff = np.nan
    if not pilot and seed in (131, 431) and arm == "derivative":
        frozen = pd.read_csv(RESULTS / "brush_fit.csv").query("model == 'field'")
        original = frozen[frozen.seed == seed].iloc[0]
        if joint_epoch != original.epoch or abs(original.criterion - reference) > 1e-10:
            raise ValueError("Original validation record changed")
        if seed == 431:
            with np.load(DEST / "field.npz") as original:
                diff = max(np.max(abs(original[k] - joint[k])) for k in joint)
            if diff > 1e-6:
                raise ValueError("Original network parameters changed")
    return (
        params,
        display,
        dict(
            rec,
            joint_epoch=joint_epoch,
            best_joint=reference,
            total_s=time.perf_counter() - start,
            export_drift=drift,
            ref_drift=diff,
            parameters=n,
        ),
    )


def run(stage):
    if stage == "labels":
        return more()
    if stage not in ("pilot", "fit"):
        raise ValueError("Check stage")
    torch.set_num_threads(1)
    data = samples()
    pilot = stage == "pilot"
    if not pilot:
        OUT.mkdir(exist_ok=True, parents=True)
    history, records = [], []
    for i, seed in enumerate(PAIRS[:1] if pilot else PAIRS):
        for arm in ARMS if i % 2 == 0 else ARMS[::-1]:
            params, scores, rec = paired(data, seed, arm, pilot)
            print(
                arm,
                seed,
                rec["epoch"],
                round(rec["integral"], 7),
                round(rec["total_s"], 2),
                flush=True,
            )
            if not pilot:
                path = OUT / f"{arm}-{seed}.npz"
                np.savez(path, **params)
                records.append(dict(rec, bytes=path.stat().st_size))
                history.extend(scores)
                write("brush_matched_fit", records)
                write("brush_matched_epochs", history)
    if not pilot:
        winners = {
            k: min(
                (item for item in records if item["model"] == k), key=lambda item: item["integral"]
            )["seed"]
            for k in ARMS
        }
        (OUT / "winners.json").write_text(json.dumps(winners, sort_keys=True, indent=2) + "\n")
        print(winners, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
