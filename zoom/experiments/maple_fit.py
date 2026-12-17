"""Train only the compact predictor. Select the epoch on tuning pairs."""

import sys
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten

from src.maple import Selector, divergence, inputs, objective
from src.maple_data import CHECKPOINT, EPOCHS, FIT, HOME, NAMES, SEED, WEIGHTS, Training, digest
from src.rowan import check
from src.velocity_store import check_seals

from .common import write


def evaluate(model, source):
    model.eval()
    totals = np.zeros(len(NAMES))
    drift = 0.0
    seen = 0
    for i, ix in enumerate(source.batches()):
        x, y = source.get(ix)
        v = model(*inputs(x))
        loss = divergence(v, mx.array(y))
        probs = np.asarray(mx.softmax(v, axis=1, precise=True))
        if i == 0:
            s = min(8, len(ix))
            direct = mx.softmax(model(*inputs(tuple(a[:s] for a in x))), axis=1, precise=True)
            drift = float(np.max(np.abs(np.asarray(direct) - probs[:s])))
        totals += np.asarray(loss).sum(0, dtype=float)
        seen += len(ix)
    check(seen == len(source.ask) and np.isfinite(totals).all() and drift < 1.0e-4)
    return totals / seen, drift


def changes(pool, rng, pilot):
    result = []
    for group in pool:
        result.extend((group, ix) for ix in group.batches(rng))
    rng.shuffle(result)
    if pilot:
        result = result[:8]
    return result


def run(pilot):
    names = ["ROWAN-FIELD-PILOT"] if pilot else ["ROWAN-FIELD-" + v.upper() for v in ("tune", *FIT)]
    check_seals("ROWAN-CORE", "MAPLE-PLAN", "MAPLE-DATA", "MAPLE-CORE", "MAPLE-FIT-CODE", *names)
    HOME.mkdir(exist_ok=True, parents=True)
    file = HOME / "pilot.safetensors" if pilot else CHECKPOINT
    if not pilot and file.exists():
        raise FileExistsError("Preserve earlier fitted predictor")
    start = time.perf_counter()
    mx.random.seed(SEED)
    rng = np.random.default_rng(SEED + 1)
    model = Selector()
    params = sum(v.size for _, v in tree_flatten(model.parameters()))
    step = nn.value_and_grad(model, objective)
    opt = optim.AdamW(learning_rate=0.001, weight_decay=0.025, bias_correction=True)
    tune = Training.load("pilot" if pilot else "tune")
    pool = [Training.load("fit")] if pilot else [Training.load(k) for k in FIT]
    count = sum(len(g.ask) for g in pool)
    check((pilot or count == 74546) and not any(g.name == tune.name for g in pool))
    setup = time.perf_counter() - start
    print("prepared", params, count, len(tune.ask), setup, flush=True)
    rows = []
    best = np.inf
    epochs = 1 if pilot else EPOCHS
    for e in range(epochs):
        jobs = changes(pool, rng, pilot)
        model.train()
        seen = 0
        objective_sum = 0.0
        t = time.perf_counter()
        for j, (group, ix) in enumerate(jobs):
            x, y = group.get(ix)
            i = e * len(jobs) + j
            progress = i / max(1, len(jobs) * epochs - 1)
            opt.learning_rate = 0.0015 * min(1.0, (i + 1) / 45.0) * (0.10 + 0.90 * (1.0 - progress))
            value, grads = step(model, inputs(x), mx.array(y))
            grads, norm = optim.clip_grad_norm(grads, 1.0)
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state, value, norm)
            loss = float(value.item())
            check(np.isfinite(loss + float(norm.item())))
            objective_sum += loss * len(ix)
            seen += len(ix)
            if j % 100 == 0:
                print(
                    e,
                    j,
                    len(jobs),
                    round(objective_sum / seen, 6),
                    time.perf_counter() - start,
                    flush=True,
                )
        end = time.perf_counter()
        check(pilot or seen == count)
        metrics, drift = evaluate(model, tune)
        total = float(metrics @ np.array(WEIGHTS))
        selected = total < best
        if selected:
            model.save_weights(str(file))
            best = total
        row = dict(
            epoch=e + 1,
            parameters=params,
            seen=seen,
            valid=len(tune.ask),
            batches=len(jobs),
            fit=objective_sum / seen,
            value=total,
            improved=int(selected),
            **dict(zip(NAMES, metrics, strict=True)),
            drift=drift,
            setup=setup,
            train=end - t,
            validation=time.perf_counter() - end,
            elapsed=time.perf_counter() - start,
            bytes=file.stat().st_size,
            sha256=digest(file),
        )
        print(row, flush=True)
        rows.append(row)
        write("maple_pilot" if pilot else "maple_fit", rows)
    model.load_weights(str(file))
    v, _ = evaluate(model, tune)
    check(abs(v @ np.array(WEIGHTS) - best) < 1.0e-7)
    print("verified", file.name, best, digest(file), flush=True)


if __name__ == "__main__":
    run({"pilot": True, "fit": False}[sys.argv[1]])
