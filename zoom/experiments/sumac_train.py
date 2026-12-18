"""Joint reader fitting. Selection is by total loss on tune. No access to check or deployment labels."""

import hashlib
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten

from src.data import RESULTS
from src.rowan import check
from src.rowan_data import FIT, digest
from src.sumac import MODES
from src.sumac_data import EPOCHS, HOME, SEED, Examples, checkpoint, order, table
from src.sumac_net import WEIGHTS, Reader, inputs, losses, objective
from src.velocity_store import check_seals

from .common import write

KEYS = "start end interior teach_start teach_end effect late attention rank binary".split()


def batch(data, ix):
    x, t = data.get(ix)
    return inputs(x), tuple(mx.array(a) for a in t)


def evaluate(model, data):
    model.eval()
    total = np.zeros(len(WEIGHTS))
    n = 0
    picked = 0
    spans = 0
    count = 0
    stable = 0.0
    for ix in data.batches():
        x, y = batch(data, ix)
        pred, score = model(*x)
        observed = losses(pred, score, y)
        mx.eval(observed, score, pred)
        if not n:
            swap = np.arange(len(ix)) ^ 1
            r, t = model(*(v[mx.array(swap)] for v in x))
            stable = max(
                np.abs(np.asarray(r) - np.asarray(pred)[swap]).max(),
                np.abs(np.asarray(t) - np.asarray(score)[swap]).max(),
            )
        n += len(ix)
        total += np.asarray(observed) * len(ix)
        # Truth order is a trainer convention. The reader does not consume any ordering features.
        picked += np.sum(np.asarray(score)[::2] > np.asarray(score)[1::2])
        ids = np.asarray(pred)[::2, :, :2].argmax(1)
        spans += np.sum((ids == data.gold[ix[::2]]).all(1))
        count += np.sum(data.gold[ix[::2], 0] >= 0)
    check(n == len(data.ask) and np.isfinite(total).all() and stable < 0.002)
    return dict(
        loss=float(total @ WEIGHTS / n),
        pairs=n // 2,
        source=int(picked),
        independent=int(spans),
        available=int(count),
        max_order_error=float(stable),
        **dict(zip(KEYS, map(float, total / n), strict=True)),
    )


def train(mode, pilot):
    mx.random.seed(SEED)
    rng = np.random.default_rng(SEED)
    mx.set_cache_limit(160 * 1024**2)
    name = mode if not pilot else "pilot_" + mode
    start = time.perf_counter()
    HOME.mkdir(exist_ok=True, parents=True)
    file = checkpoint(name)
    temp = HOME / f"{name}_best.safetensors"
    if file.exists() or temp.exists() or (RESULTS / f"sumac_{name}.csv").exists():
        raise FileExistsError(name)
    model = Reader(mode)
    mx.eval(model.parameters())
    initial = hashlib.sha256()
    params = 0
    for k, v in sorted(tree_flatten(model.parameters())):
        initial.update(k.encode())
        initial.update(np.asarray(v).tobytes())
        params += v.size
    opt = optim.AdamW(learning_rate=1.0e-4, weight_decay=0.01)
    step = nn.value_and_grad(model, objective)
    tune = Examples.load("pilot" if pilot else "tune")
    pool = [Examples.load(k) for k in (("fit",) if pilot else FIT)]
    questions = sum(len(x.ask) // 2 for x in pool)
    check(pilot or questions == 37273)
    available = sum(int(np.sum(d.gold[:, 0] >= 0)) for d in pool)
    setup = time.perf_counter() - start
    print(name, params, questions, available, setup, initial.hexdigest(), flush=True)
    epochs = 1 if pilot else EPOCHS
    best = float("inf")
    rows = []
    for epoch in range(epochs):
        jobs = order(pool, rng)
        if pilot:
            jobs = jobs[:10]
        trace = hashlib.sha256()
        seen = 0
        tokens = padded = 0
        total = 0.0
        t0 = time.perf_counter()
        model.train()
        for j, (d, ix) in enumerate(jobs):
            trace.update(d.split.encode())
            trace.update(ix.astype("<i4").tobytes())
            i = epoch * len(jobs) + j
            y = i / max(1, len(jobs) * epochs - 1)
            opt.learning_rate = 0.0012 * min(1, (i + 1) / 100) * (0.1 + 0.9 * (1 - y))
            x, t = batch(d, ix)
            val, g = step(model, x, t)
            g, norm = optim.clip_grad_norm(g, 1.0)
            opt.update(model, g)
            mx.eval(val, norm, model.parameters(), opt.state)
            value = float(val.item())
            check(np.isfinite(value + float(norm.item())))
            total += value * len(ix)
            seen += len(ix)
            tokens += int(d.length[ix].sum())
            padded += len(ix) * x[3].shape[1]
            if j % 100 == 0 or j + 1 == len(jobs):
                print(
                    name,
                    epoch + 1,
                    j + 1,
                    len(jobs),
                    round(total / seen, 6),
                    round(time.perf_counter() - t0, 3),
                    mx.get_peak_memory(),
                    flush=True,
                )
        end = time.perf_counter()
        check(pilot or seen == 2 * questions)
        record = evaluate(model, tune)
        improved = record["loss"] < best
        if improved:
            model.save_weights(str(temp))
            best = record["loss"]
        row = dict(
            mode=name,
            epoch=epoch + 1,
            seed=SEED,
            weights=params,
            init=initial.hexdigest(),
            schedule=trace.hexdigest(),
            train=seen // 2,
            train_available=available,
            steps=len(jobs),
            words=tokens,
            padded=padded,
            training=total / seen,
            **record,
            chosen=int(improved),
            sha=digest(temp),
            setup_s=setup,
            fit_s=end - t0,
            selection_s=time.perf_counter() - end,
            peak=mx.get_peak_memory(),
        )
        rows.append(row)
        print(
            "selection",
            name,
            epoch + 1,
            record["loss"],
            record["source"],
            record["independent"],
            improved,
            flush=True,
        )
    temp.rename(file)
    write("sumac_" + name, rows)
    print("verified", name, digest(file), file.stat().st_size)


def verify(mode, pilot):
    mx.set_cache_limit(160 * 1024**2)
    name = "pilot_" + mode if pilot else mode
    check_seals("SUMAC-" + name.upper().replace("_", "-") + "-TRAINED")
    rows = table("sumac_" + name)
    check(len(rows) == (1 if pilot else EPOCHS))
    selected = min(rows, key=lambda r: float(r["loss"]))
    path = checkpoint(name)
    check(selected["sha"] == rows[-1]["sha"] == digest(path))
    model = Reader(mode)
    model.load_weights(str(path))
    mx.eval(model.parameters())
    tune = Examples.load("pilot" if pilot else "tune")
    replay = evaluate(model, tune)
    for k, v in replay.items():
        check(abs(float(selected[k]) - v) < 2.0e-4)
    for other in MODES:
        f = RESULTS / f"sumac_{other}.csv"
        if other != mode and not pilot and f.exists():
            compare = table("sumac_" + other)
            check(len(compare) == len(rows))
            for r, t in zip(rows, compare, strict=True):
                for key in (
                    "seed",
                    "weights",
                    "init",
                    "schedule",
                    "train",
                    "train_available",
                    "steps",
                    "words",
                    "padded",
                    "pairs",
                    "available",
                ):
                    check(r[key] == t[key])
    print(
        "verified",
        name,
        "epoch",
        selected["epoch"],
        replay["loss"],
        replay["source"],
        replay["independent"],
    )


def run(mode, act):
    check(mode in MODES and act in ("pilot", "fit", "check_pilot", "verify"))
    pilot = act in ("pilot", "check_pilot")
    names = ("pilot", "fit") if pilot else ("tune", *FIT)
    check_seals(
        "SUMAC-PLAN",
        "SUMAC-FIELD-PLAN",
        "SUMAC-FIT-PLAN",
        "SUMAC-REFERENCE",
        "SUMAC-NET",
        "SUMAC-FIT-CODE",
        "ROWAN-CORE",
        *("ROWAN-FIELD-" + v.upper() for v in names),
    )
    (train if act in ("pilot", "fit") else verify)(mode, pilot)


if __name__ == "__main__":
    run(*sys.argv[1:])
