"""Matched fitting. The full-page choice and evaluation partitions are not read here."""

import argparse
import hashlib
from time import perf_counter as clock

import mlx.core as mx
import numpy as np

from src.almond_fit import (
    ARMS,
    EPOCHS,
    PARAMETERS,
    SEED,
    batch,
    dataset,
    diagnostics,
    model_path,
    schedule,
)
from src.almond_net import Trainer, assign, fingerprint, initial, losses, predict
from src.guten import check
from src.sumac_data import table
from src.tulip import digest
from src.velocity_store import check_seals

from .common import write


def seal():
    check_seals(
        "ALMOND-NET",
        "ALMOND-INPUTS",
        "ALMOND-FIT-PLAN",
        "ALMOND-PILOT-CODE",
        "ALMOND-PILOT",
        "ALMOND-TRAIN-CODE",
        "CUMIN-TRAINED",
    )
    mx.set_cache_limit(160 * 1024**2)
    mx.random.seed(SEED)


def validate(net, dev):
    score = np.full((3, len(dev)), np.nan, "d")
    history = hashlib.sha256()
    for ix in schedule(dev):
        x, y = batch(dev, ix)
        z = predict(net, tuple(map(mx.array, x)))
        total = losses(z, *map(mx.array, y))
        val = np.asarray(z)
        check(np.isfinite(val).all())
        history.update(val.tobytes())
        score[:, ix] = np.asarray(total)
    check(np.isfinite(score).all())
    hist = history.hexdigest()
    stats = dict(zip(ARMS, score.mean(axis=1), strict=True))
    for k, j in (("shared_prompt", 1), ("new_prompt", 0)):
        keep = np.array([e.shared == j for e in dev])
        stats[k] = float(score[0, keep].mean())
    return dict(**stats, logits=hist)


def selected(mode):
    rows = table("almond_fit_" + mode)
    chosen = min(rows[1:], key=lambda r: (float(r["local"]), int(r["epoch"])))
    check(len(rows) == EPOCHS + 1 and rows[-1]["sha"] == chosen["sha"])
    check(all(r["mode"] == mode and int(r["epoch"]) == j for j, r in enumerate(rows)))
    return chosen


def load(mode):
    check_seals("ALMOND-" + mode.upper() + "-FIT")
    f = model_path(mode)
    row = selected(mode)
    check(row["sha"] == digest(f))
    net, init = initial(mx.float16)
    state = mx.load(str(f))
    check(fingerprint(init) == row["initial"] and fingerprint(state) == row["weights"])
    check(
        set(init) == set(state)
        and all(init[k].shape == v.shape and v.dtype == mx.float32 for k, v in state.items())
    )
    assign(net, state)
    mx.eval(net.w)
    return net, row


def audit(train, dev):
    for k, ex, receipt in zip(
        ("train", "check"), (train, dev), table("almond_schedule"), strict=True
    ):
        check({t: str(v) for t, v in diagnostics(ex, k).items()} == receipt)


def run(mode, action):
    seal()
    train, dev = dataset()
    audit(train, dev)
    if action == "verify":
        net, row = load(mode)
        trial = validate(net, dev)
        check(all(str(v) == row[k] for k, v in trial.items()))
        if mode != ARMS[0]:
            for a, b in zip(
                table("almond_fit_" + ARMS[0]), table("almond_fit_" + mode), strict=True
            ):
                for key in (
                    "seed",
                    "epoch",
                    "steps",
                    "initial",
                    "schedule",
                    "crops",
                    "tokens",
                    "padded",
                    "params",
                ):
                    check(a[key] == b[key], key)
        print("verified", mode, row["epoch"], row["local"], row["logits"], flush=True)
        return
    jobs = [[], *[schedule(train, h) for h in range(EPOCHS)]]
    t = Trainer(mode, sum(map(len, jobs)))
    initial_hash = fingerprint(t.state)
    update = 0
    best = float("inf")
    sha = ""
    f = model_path(mode)
    out = []
    for epoch, batches in enumerate(jobs):
        tick = clock()
        total = peak = 0.0
        cases = crops = used = pad = 0
        order = hashlib.sha256()
        for j, ix in enumerate(batches):
            x, y = batch(train, ix)
            order.update(ix.astype("<i4").tobytes())
            loss, norm = t.update(update, x, y)
            update += 1
            cases += len(ix)
            crops += sum(train[i].n for i in ix)
            used += int(x[2].sum()) - len(x[2]) + sum(train[i].n for i in ix)
            pad += x[0].size
            peak = max(peak, norm)
            total += len(ix) * loss
            if j % 100 == 0 or j + 1 == len(batches):
                print(
                    mode,
                    epoch,
                    j + 1,
                    len(batches),
                    round(total / cases, 6),
                    round(peak, 5),
                    round(clock() - tick, 2),
                    mx.get_peak_memory(),
                    flush=True,
                )
        elapsed = clock() - tick
        if epoch:
            check((cases, crops, used) == (10946, 43717, 5849422))
        assign(t.net, t.state)
        mx.eval(t.net.w)
        start = clock()
        metrics = validate(t.net, dev)
        seconds = clock() - start
        state = fingerprint(t.state)
        improved = epoch > 0 and metrics["local"] < best
        if improved:
            best = metrics["local"]
            pending = f.with_suffix(".stage.safetensors")
            mx.save_safetensors(str(pending), t.state)
            check(fingerprint(mx.load(str(pending))) == state)
            pending.replace(f)
            sha = digest(f)
        row = dict(
            mode=mode,
            seed=SEED,
            epoch=epoch,
            steps=len(batches),
            schedule=order.hexdigest(),
            initial=initial_hash,
            params=PARAMETERS,
            cases=cases,
            crops=crops,
            tokens=used,
            padded=pad,
            training=elapsed,
            diagnostic=seconds,
            loss=total / max(cases, 1),
            norm=peak,
            **metrics,
            saved=int(improved),
            weights=state,
            sha=sha,
            peak=mx.get_peak_memory(),
        )
        print("epoch", mode, epoch, metrics, improved, flush=True)
        out.append(row)
    check(update == t.n and sha)
    write("almond_fit_" + mode, out)
    print("verified", mode, "export", update, sha, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=ARMS)
    p.add_argument("action", choices=("export", "verify"))
    args = p.parse_args()
    run(args.mode, args.action)
