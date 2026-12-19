"""Continue from the same PINE model, with the exact same assignments for all fits."""

import sys
from time import perf_counter as clock

import mlx.core as mx
import numpy as np

from src.guten import check
from src.linden import HOME, MODES, RATE, SEED, checkpoint
from src.linden_data import Panel, schedules, tag
from src.linden_net import MIXED, Trainer, assign, infer, restore_fit
from src.pine_data import chunks
from src.pine_reader import loss
from src.rowan_data import FIT
from src.sumac_data import table
from src.tulip import digest
from src.velocity_store import check_seals

from .common import write


def measure(net, tune, mode):
    n = len(tune.lengths)
    acc = 0.0
    packed = []
    for ix in chunks(tune.lengths):
        x, y, _, path, _ = tune.batch(mode, ix, RATE)
        output = infer(net, *x)
        val = loss(output, *y)
        mx.eval(val, output)
        acc += float(val.item()) * len(ix)
        packed.append(np.asarray(output)[path.final])
    from hashlib import sha256

    result = acc / n
    check(n == 2048 and np.isfinite(result))
    return result, sha256(np.vstack(packed).tobytes()).hexdigest()


def kept(row):
    return {
        k: str(row[k])
        for k in (
            "pass_id",
            "samples",
            "pairs",
            "retained",
            "schedule",
            "steps",
            "updates",
            "padded",
            "initial",
            "initial_decisions",
        )
    }


def run(mode, action):
    check(mode in MODES and action in ("export", "verify"))
    base = (
        "LINDEN-PLAN",
        "LINDEN-FIT-PLAN",
        "LINDEN-CORE",
        "LINDEN-DEVICE",
        "LINDEN-PILOT-CODE",
        "PINE-READER",
        "PINE-FIT",
        "PINE-DATA",
        "MAPLE-CORE",
        "POPLAR-CORE",
        "POPLAR-DEVICE",
        "LINDEN-PILOT",
        "LINDEN-TRAIN-CODE",
    )
    names = (*FIT, "tune")
    extras = [kind + part.upper() for part in names for kind in ("PINE-INDEX-", "ROWAN-FIELD-")]
    if mode != MODES[0]:
        extras.append("LINDEN-" + MODES[0].upper() + "-FIT")
    if action == "verify":
        extras.append("LINDEN-" + mode.upper() + "-FIT")
    check_seals(*base, *extras)
    t = clock()
    mx.random.seed(SEED)
    tune = Panel.load("tune")
    if action == "verify":
        net, row = restore_fit(mode)
        val, z = measure(net, tune, mode)
        check(val == float(row["valid"]) and z == row["decisions"] and tune.key == row["tune"])
        data = table("linden_fit_" + mode)
        ref = table("linden_fit_" + MODES[0])
        check(len(data) == len(ref) == 3)
        for a, b in zip(data, ref, strict=True):
            check(kept(a) == kept(b))
        print("verified", mode, row["pass_id"], val, z, flush=True)
        return
    HOME.mkdir(exist_ok=True, parents=True)
    file = checkpoint(mode)
    if file.exists():
        raise FileExistsError(file)
    pool = {k: Panel.load(k) for k in FIT}
    plan = schedules(pool)
    size = sum(len(a) for a in plan)
    check(size == 4664)
    count = sum(len(p.lengths) for p in pool.values())
    check(count == 74546)
    model = Trainer(mode, size)
    cost = sum(x.size for x in model.state.values())
    assign(model.net, model.state)
    initial, first = measure(model.net, tune, mode)
    setup = clock() - t
    print("prepared", mode, cost, count, initial, setup, flush=True)
    pos = 0
    best = float("inf")
    data = []
    for epoch, jobs in enumerate(([], *plan)):
        started = clock()
        seen = eligible = retained = used = padded = 0
        total = 0.0
        for j, (k, ix, rate) in enumerate(jobs):
            x, y, pack, path, z = pool[k].batch(mode, ix, rate)
            err, norm = model.update(pos, x, y)
            pos += 1
            total += len(ix) * err
            seen += len(ix)
            eligible += int((ix % 2 == 0).sum())
            retained += int((np.asarray(y[-1])[:, 0] > 0).sum())
            used += int(path.first.sum() + path.final.sum()) * 6
            padded += int(path.first.size + path.final.size) * 6
            if j < 2 or j % 100 == 99 or j + 1 == len(jobs):
                print(
                    "train",
                    mode,
                    epoch,
                    j + 1,
                    len(jobs),
                    round(err, 4),
                    round(total / seen, 4),
                    round(norm, 4),
                    round(clock() - started, 2),
                    flush=True,
                )
        elapsed = clock() - started
        check(epoch == 0 or seen == count and eligible == count // 2)
        assign(model.net, model.state)
        valid, outputs = measure(model.net, tune, mode) if epoch else (initial, first)
        improved = valid < best
        if improved:
            best = valid
            f = file.with_suffix(".pending.safetensors")
            state = {k: v.astype(MIXED) for k, v in model.state.items()}
            mx.save_safetensors(str(f), state)
            f.replace(file)
        data.append(
            dict(
                mode=mode,
                seed=SEED,
                pass_id=epoch,
                weights=cost,
                valid=valid,
                initial=initial,
                improved=int(improved),
                loss=total / max(1, seen),
                steps=len(jobs),
                schedule=tag(jobs),
                samples=count,
                pairs=seen,
                positives=eligible,
                retained=retained,
                updates=used,
                padded=padded,
                initial_decisions=first,
                decisions=outputs,
                setup=setup,
                train=elapsed,
                elapsed=clock() - t,
                bytes=file.stat().st_size,
                sha=digest(file),
                tune=tune.key,
                **{k + "_cache": v.key for k, v in pool.items()},
            )
        )
        if mode != MODES[0]:
            check(kept(data[-1]) == kept(table("linden_fit_" + MODES[0])[epoch]))
        print("pass", mode, epoch, valid, best, outputs, round(clock() - t, 2), flush=True)
    check(pos == size)
    write("linden_fit_" + mode, data)
    net, row = restore_fit(mode)
    check(float(row["valid"]) == best)
    print("stored", mode, row["sha"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
