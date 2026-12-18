"""Matched adaptation. Only training and development labels enter this script."""

import hashlib
import sys
from time import perf_counter as clock

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten

from src.data import RESULTS
from src.guten import check
from src.myrtle import EPOCHS, SEED, choice, dev_score, labels, rate, schedule
from src.myrtle_data import HOME, MODE, Panel, origin
from src.myrtle_net import Reader, infer, objective
from src.rowan_data import digest
from src.sumac_data import table
from src.tulip import save
from src.velocity_store import check_seals

from .common import write
from .lilac_inputs import dataset


def seal():
    check_seals(
        "MYRTLE-INPUTS",
        "MYRTLE-INPUT-CODE",
        "MYRTLE-FIT-PLAN",
        "MYRTLE-STABILITY-PLAN",
        "MYRTLE-NET",
        "MYRTLE-PILOT",
        "MYRTLE-TRAIN-CODE",
    )
    origin()
    mx.random.seed(SEED)
    mx.set_cache_limit(160 * 1024**2)


def weight_path(mode):
    check(mode in MODE)
    return HOME / (mode + ".safetensors")


def start_model():
    model = Reader()
    mx.eval(model.parameters())
    initial = hashlib.sha256()
    count = 0
    for k, v in sorted(tree_flatten(model.parameters())):
        initial.update(k.encode())
        initial.update(np.asarray(v).tobytes())
        count += v.size
    check(count == 1108227)
    return model, initial.hexdigest(), count


def fit(mode):
    seal()
    p = Panel.load("train")
    dev = Panel.load("dev")
    raw = dataset("dev")
    target = weight_path(mode)
    name = "myrtle_" + mode
    temp = HOME / (mode + "_candidate.safetensors")
    if target.exists() or (RESULTS / (name + ".csv")).exists():
        raise FileExistsError(mode)
    model, signature, count = start_model()
    data = dataset("train")
    plans = list(schedule(data, p))
    epochs = sum(z for _, z in plans)
    y_train = labels(data)
    present = epochs.sum(1) > 0
    check(len(plans) == EPOCHS and (epochs[:, 0] == 0).all() and (epochs[present, 1:] == 2).all())
    check(len(y_train) == 5832 and present.sum() == 5740 and (y_train >= 0).sum() == 5724)
    check((y_train[~present] < 0).all())
    total = sum(len(jobs) for jobs, _ in plans)
    print(mode, signature, count, total, flush=True)
    opt = optim.AdamW(learning_rate=1.0e-4, weight_decay=0.01)
    step = nn.value_and_grad(model, objective)
    lengths = p.length
    records = []
    updates = 0
    first = clock()
    trace = hashlib.sha256()
    best = None
    for epoch, (jobs, _) in enumerate(plans, 1):
        tic = clock()
        model.train()
        seen = eligible = changed = padded = words = 0
        cost = maximum = 0.0
        for j, (ix, y, perm) in enumerate(jobs):
            for v in (ix, y, perm):
                trace.update(v.astype("<i4").tobytes())
            opt.learning_rate = rate(updates, total)
            x = tuple(mx.array(z) for z in p.inputs(ix))
            value, grad = step(model, x, mx.array(y), mx.array(perm), mode)
            grad, norm = optim.clip_grad_norm(grad, 1.0)
            opt.update(model, grad)
            mx.eval(value, norm, model.parameters(), opt.state)
            loss = float(value.item())
            g = float(norm.item())
            check(np.isfinite(loss + g) and g >= 0)
            maximum = max(maximum, g)
            seen += len(y)
            eligible += int((y >= 0).sum())
            changed += int(np.sum(perm // 4 != np.arange(len(perm)) // 4))
            padded += x[0].size
            words += int(lengths[ix].sum())
            cost += len(y) * loss
            updates += 1
            if j % 50 == 0 or j + 1 == len(jobs):
                print(
                    mode,
                    epoch,
                    j + 1,
                    len(jobs),
                    round(cost / seen, 5),
                    round(maximum, 4),
                    round(clock() - tic, 2),
                    mx.get_peak_memory(),
                    flush=True,
                )
        end = clock()
        check(seen == 5740 and eligible == 5724)
        logits = infer(model, dev)
        check(np.isfinite(logits).all())
        row = dict(
            mode=mode,
            seed=SEED,
            init=signature,
            params=count,
            epoch=epoch,
            steps=len(jobs),
            schedule=trace.hexdigest(),
            training_rows=len(y_train),
            no_group=len(y_train) - seen,
            seen=seen,
            eligible=eligible,
            shuffled=changed,
            tokens=words,
            padded=padded,
            training=end - tic,
            loss=cost / seen,
            maxnorm=maximum,
            dev_time=clock() - end,
            **dev_score(logits, raw),
        )
        improved = best is None or choice(row) > choice(best)
        if improved:
            model.save_weights(str(temp))
            best = row
        records.append(
            dict(
                row,
                improved=int(improved),
                sha=digest(temp),
                scores=hashlib.sha256(logits.tobytes()).hexdigest(),
                peak=mx.get_peak_memory(),
            )
        )
        print(
            "selection", mode, epoch, choice(row), improved, round(clock() - first, 2), flush=True
        )
    check(total == updates)
    temp.replace(target)
    write(name, records)


def load(mode):
    check_seals("MYRTLE-" + mode.upper() + "-TRAINED")
    rows = table("myrtle_" + mode)
    row = max(rows, key=choice)
    model, init, count = start_model()
    check(
        len(rows) == EPOCHS and {r["init"] for r in rows} == {init} and count == int(row["params"])
    )
    check(digest(weight_path(mode)) == row["sha"] == rows[-1]["sha"])
    model.load_weights(str(weight_path(mode)))
    model.eval()
    mx.eval(model.parameters())
    return model, row


def verify(mode):
    seal()
    model, row = load(mode)
    logits = infer(model, Panel.load("dev"))
    check(hashlib.sha256(logits.tobytes()).hexdigest() == row["scores"])
    result = dev_score(logits, dataset("dev"))
    check(all(str(v) == row[k] for k, v in result.items()))
    if mode != MODE[0]:
        prior = table("myrtle_" + MODE[0])
        for a, b in zip(prior, table("myrtle_" + mode), strict=True):
            for k in (
                "seed",
                "init",
                "params",
                "epoch",
                "steps",
                "schedule",
                "training_rows",
                "no_group",
                "seen",
                "eligible",
                "shuffled",
                "tokens",
                "padded",
            ):
                check(a[k] == b[k])
    save(HOME / (mode + "_dev.npz"), dict(logits=logits))
    print("verified", mode, row["epoch"], choice(row), row["sha"], flush=True)


if __name__ == "__main__":
    act, kind = sys.argv[1:]
    check(kind in MODE)
    {"fit": fit, "verify": verify}[act](kind)
