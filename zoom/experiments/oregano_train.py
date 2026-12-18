"""Matched direct and whole-answer fits. Read no later question partition."""

import hashlib
import sys
import time

import mlx.core as mx
import numpy as np

from src.almond_fit import EPOCHS, SEED, schedule
from src.almond_net import assign, fingerprint
from src.guten import check
from src.oregano import ARMS, WEIGHTS, batch, dataset, model_path
from src.oregano_net import N_PARAMETERS, Trainer, initial, losses, predict
from src.sumac_data import table
from src.tulip import digest
from src.velocity_store import check_seals

from .common import write
from .oregano_pilot import seal


def validation(net, dev):
    h = hashlib.sha256()
    y = np.full((len(WEIGHTS), len(dev)), np.nan, "d")
    for ix in schedule(dev):
        x, t = batch(dev, ix)
        z = predict(net, tuple(map(mx.array, x)))
        value = losses(z, *map(mx.array, t), reweight=False)
        logits = np.asarray(z)
        check(np.isfinite(logits).all())
        h.update(logits.tobytes())
        y[:, ix] = np.asarray(value)
    check(np.isfinite(y).all())
    primary = y[WEIGHTS.index("complete")]
    positive = np.array([e.k.max() for e in dev])
    stats = dict(zip(WEIGHTS, y.mean(axis=1).tolist(), strict=True))
    for k, j in (
        ("negative", positive == 0),
        ("one", positive == 1),
        ("many", positive > 1),
        ("shared_prompt", np.array([e.shared == 1 for e in dev])),
    ):
        check(j.any() and not j.all())
        stats[k] = float(primary[j].mean())
    return dict(**stats, logits=h.hexdigest())


def chosen(mode):
    rows = table("oregano_fit_" + mode)
    row = min(rows[1:], key=lambda r: (float(r["complete"]), int(r["epoch"])))
    check(len(rows) == EPOCHS + 1 and rows[-1]["sha"] == row["sha"])
    check(all(r["arm"] == mode and int(r["epoch"]) == i for i, r in enumerate(rows)))
    return row


def load(mode):
    check_seals("OREGANO-" + mode.upper() + "-FIT", "OREGANO-TRAIN-CODE", "OREGANO-PILOT")
    row = chosen(mode)
    f = model_path(mode)
    check(digest(f) == row["sha"])
    net, start = initial(mx.float16)
    state = mx.load(str(f))
    check(fingerprint(start) == row["initial"] and fingerprint(state) == row["weights"])
    check(
        set(start) == set(state)
        and all(v.shape == start[k].shape and v.dtype == mx.float32 for k, v in state.items())
    )
    assign(net, state)
    mx.eval(net.w)
    return net, row


def run(mode, action):
    check(mode in ARMS and action in ("export", "verify"))
    seal()
    check_seals("OREGANO-TRAIN-CODE", "OREGANO-PILOT")
    train, dev, rows = dataset()
    check(table("oregano_inputs") == [{k: str(v) for k, v in r.items()} for r in rows])
    if action == "verify":
        net, row = load(mode)
        stats = validation(net, dev)
        check(all(str(v) == row[k] for k, v in stats.items()))
        print("verified", mode, row["epoch"], row["complete"], row["logits"], flush=True)
        return
    f = model_path(mode)
    stages = [[], *[schedule(train, j) for j in range(EPOCHS)]]
    t = Trainer(mode, sum(map(len, stages)))
    start = fingerprint(t.state)
    update = 0
    best = float("inf")
    sha = ""
    out = []
    ledger = table("oregano_batches")
    for epoch, batches in enumerate(stages):
        tick = time.perf_counter()
        total = peak = 0.0
        n = pad = 0
        order = hashlib.sha256()
        fingerprint_arrays = hashlib.sha256()
        for j, ix in enumerate(batches):
            x, y = batch(train, ix)
            order.update(ix.astype("<i4").tobytes())
            for v in x + y:
                fingerprint_arrays.update(v.tobytes())
            value, norm = t.update(update, x, y)
            update += 1
            total += value * len(ix)
            peak = max(norm, peak)
            n += len(ix)
            pad += x[0].size
            if (j + 1) % 100 == 0 or j + 1 in (1, 2, len(batches)):
                print(
                    "train",
                    mode,
                    epoch,
                    j + 1,
                    len(batches),
                    round(total / n, 7),
                    round(peak, 6),
                    round(time.perf_counter() - tick, 2),
                    mx.get_peak_memory(),
                    flush=True,
                )
        training = time.perf_counter() - tick
        if epoch:
            receipt = ledger[epoch - 1]
            check(
                receipt["order"] == order.hexdigest()
                and receipt["inputs"] == fingerprint_arrays.hexdigest()
                and n == 10946
                and pad == int(receipt["padded"])
                and len(batches) == int(receipt["steps"])
            )
        assign(t.net, t.state)
        mx.eval(t.net.w)
        tick = time.perf_counter()
        stats = validation(t.net, dev)
        elapsed = time.perf_counter() - tick
        state = fingerprint(t.state)
        saved = epoch > 0 and stats["complete"] < best
        if saved:
            best = stats["complete"]
            pending = f.with_suffix(".stage.safetensors")
            mx.save_safetensors(str(pending), t.state)
            check(fingerprint(mx.load(str(pending))) == state)
            pending.replace(f)
            sha = digest(f)
        row = dict(
            arm=mode,
            seed=SEED,
            epoch=epoch,
            steps=len(batches),
            cases=n,
            padded=pad,
            schedule=order.hexdigest(),
            inputs=fingerprint_arrays.hexdigest(),
            initial=start,
            params=N_PARAMETERS,
            training=training,
            diagnostic=elapsed,
            loss=total / max(1, n),
            norm=peak,
            **stats,
            saved=int(saved),
            weights=state,
            sha=sha,
            peak=mx.get_peak_memory(),
        )
        out.append(row)
        print(
            "stored",
            mode,
            epoch,
            stats["complete"],
            stats["many"],
            sha,
            round(elapsed, 3),
            flush=True,
        )
    check(sha and update == 3650 and digest(f) == sha)
    other = ARMS[1 - ARMS.index(mode)]
    from src.data import RESULTS

    if (RESULTS / f"oregano_fit_{other}.csv").exists():
        for i, (r, q) in enumerate(zip(out, table("oregano_fit_" + other), strict=True)):
            check(
                all(
                    str(r[k]) == q[k]
                    for k in (
                        "seed",
                        "epoch",
                        "steps",
                        "initial",
                        "params",
                        "inputs",
                        "schedule",
                        "padded",
                    )
                )
            )
            if i == 0:
                check(r["logits"] == q["logits"])
    write("oregano_fit_" + mode, out)
    print("chosen", mode, chosen(mode)["epoch"], sha, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
