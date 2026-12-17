"""Fine-tune a single shared reader. Keep the forecast and all embeddings frozen."""

import sys
import time

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

from src.net import Net
from src.pine import FRACTIONS, MAIN, SELECTORS
from src.pine_data import SEED, Train, chunks, student
from src.pine_reader import infer, loss, restore, update_keys
from src.rowan import check
from src.rowan_data import FIT, digest
from src.velocity_store import check_seals

from .common import write


def measure(net, tune, pilot):
    losses = rows = 0
    size = 64 if pilot else len(tune.book.data.ask)
    for ix in chunks(tune.book.data.lengths[:size]):
        policy, args = tune.batch(ix, MAIN, 0.25)
        y = infer(net, *map(mx.array, policy.inputs()))
        value = float(loss(y, *map(mx.array, args)).item())
        losses += value * len(ix)
        rows += len(ix)
    check(rows == size and np.isfinite(losses))
    return losses / rows


def schedule(pool, rng, pilot):
    jobs = [(key, ix) for key, t in pool.items() for ix in chunks(t.book.data.lengths, rng)]
    rng.shuffle(jobs)
    if pilot:
        jobs = jobs[:9]
    combinations = [(k, v) for k in SELECTORS for v in FRACTIONS]
    choose = []
    while len(choose) < len(jobs):
        rng.shuffle(combinations)
        choose.extend(combinations)
    return [(*j, *m) for j, m in zip(jobs, choose[: len(jobs)], strict=True)]


def run(pilot):
    names = FIT[:1] if pilot else FIT
    check_seals(
        "OAK-AGREEMENT",
        "OAK-CORE",
        "PINE-PLAN",
        "PINE-CORE",
        "PINE-DATA",
        "PINE-READER",
        "PINE-FIT-CODE",
        "PINE-INDEX-CODE",
        "ROWAN-CORE",
        "MAPLE-CORE",
        *["PINE-INDEX-" + k.upper() for k in (*names, "tune")],
        *["ROWAN-FIELD-" + k.upper() for k in (*names, "tune")],
    )
    if not pilot:
        check_seals("PINE-PILOT")
    start = time.perf_counter()
    file = student(pilot)
    if file.exists() and not pilot:
        raise FileExistsError("Use a fresh destination before retraining")
    mx.random.seed(SEED)
    rng = np.random.default_rng(SEED + 1)
    net = Net("reader")
    tune = Train.load("tune")
    pool = {name: Train.load(name) for name in names}
    count = sum(len(x.book.data.ask) for x in pool.values())
    check(pilot or count == 74546)
    weights = {k: v.astype(mx.float32) for k, v in update_keys(net.w).items()}
    fixed = {k: v for k, v in net.w.items() if k not in weights}
    size = sum(w.size for w in weights.values())
    mx.eval(weights)
    scale = 32.0

    def assign(state):
        net.w = {**fixed, **{k: v.astype(mx.float16) for k, v in state.items()}}

    def objective(state, x, y):
        assign(state)
        return scale * loss(infer(net, *x), *y)

    step = mx.value_and_grad(objective)
    opt = optim.AdamW(learning_rate=1.5e-5, weight_decay=0.01, bias_correction=True)
    records = []
    best = np.inf
    first = measure(net, tune, pilot)
    started = time.perf_counter() - start
    print("prepared", size, count, first, started, flush=True)
    rounds = 1 if pilot else 2
    for epoch in range(rounds):
        jobs = schedule(pool, rng, pilot)
        train = time.perf_counter()
        total = seen = used = padded = kept = eligible = 0
        for j, (k, ix, method, rate) in enumerate(jobs):
            policy, args = pool[k].batch(ix, method, rate)
            x = tuple(map(mx.array, policy.inputs()))
            y = tuple(map(mx.array, args))
            val, grads = step(weights, x, y)
            normed, norm = optim.clip_grad_norm({k: v / scale for k, v in grads.items()}, 1.0)
            index = epoch * len(jobs) + j
            opt.learning_rate = (
                1.5e-5 * min(1.0, (index + 1) / 96.0) * (1.0 - 0.88 * index / (rounds * len(jobs)))
            )
            weights = opt.apply_gradients(normed, weights)
            mx.eval(weights, opt.state, val, norm)
            error = float(val.item()) / scale
            check(np.isfinite(error + float(norm.item())))
            total += len(ix) * error
            seen += len(ix)
            eligible += int((ix % 2 == 0).sum())
            kept += int((args[-1][:, 0] > 0).sum())
            used += int(policy.first.sum() + policy.final.sum()) * 6
            padded += int(policy.first.size + policy.final.size) * 6
            if j < 2 or j % 100 == 99 or j + 1 == len(jobs):
                print(
                    epoch + 1,
                    j + 1,
                    len(jobs),
                    method,
                    rate,
                    round(total / seen, 6),
                    round(float(norm.item()), 5),
                    round(time.perf_counter() - start, 3),
                    flush=True,
                )
        end = time.perf_counter()
        check(pilot or seen == count)
        assign(weights)
        score = measure(net, tune, pilot)
        improved = score < best
        if improved:
            tmp = file.with_suffix(".temporary.safetensors")
            mx.save_safetensors(str(tmp), update_keys(net.w))
            tmp.replace(file)
            best = score
        record = dict(
            epoch=epoch + 1,
            valid=score,
            initial=first,
            improved=int(improved),
            train=total / seen,
            steps=len(jobs),
            pairs=seen,
            positives=eligible,
            kept=kept,
            token_layers=used,
            padded=padded,
            weights=size,
            setup=started,
            seconds=end - train,
            validate=time.perf_counter() - end,
            total=time.perf_counter() - start,
            bytes=file.stat().st_size,
            sha256=digest(file),
        )
        print(record, flush=True)
        records.append(record)
        write("pine_pilot" if pilot else "pine_fit", records)
    restore(net, pilot)
    final = measure(net, tune, pilot)
    check(abs(best - final) < 1.0e-6)
    print("verified", file.name, first, final, digest(file), flush=True)


if __name__ == "__main__":
    run({"pilot": True, "fit": False}[sys.argv[1]])
