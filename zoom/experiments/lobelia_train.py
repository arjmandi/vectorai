"""Train at matched capacity and price. No test passages or labels are opened here."""

import sys
from hashlib import sha256
from time import perf_counter as clock

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from src.data import RESULTS
from src.guten import check
from src.lobelia import HOME, panel
from src.lobelia_net import ARMS, criterion, infer, prepare, start
from src.myrtle import EPOCHS, SEED, choice, dev_score, labels, rate, schedule
from src.sumac_data import table
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write
from .lilac_inputs import dataset
from .lobelia_pilot import audit, parameters


def path(arm, source="best"):
    check(arm in ARMS and source in ("first", "best", "pending"))
    return HOME / (arm + "_" + source + ".safetensors")


def name(arm):
    check(arm in ARMS)
    return "lobelia_fit_" + arm


def votes(arm):
    check(arm in ARMS)
    return HOME / (arm + "_dev.npz")


def seal():
    audit()
    check_seals("LOBELIA-TRAIN-CODE", "LOBELIA-PILOT", "MYRTLE-INPUT-CODE")


def stored(arm):
    check_seals("LOBELIA-" + arm.upper() + "-FIT")
    rows = table(name(arm))
    check(len(rows) == EPOCHS)
    return rows


def reopen(arm, model, source="best"):
    rows = stored(arm)
    r = rows[0] if source == "first" else max(rows, key=choice)
    check(int(r["saved"]) == 1 and r["sha"] == digest(path(arm, source)))
    check(r["init"] == parameters(model) and rows[-1]["sha"] == max(rows, key=choice)["sha"])
    model.load_weights(str(path(arm, source)))
    model.eval()
    mx.eval(model.parameters())
    check(parameters(model) == r["trained"])
    return r


def record(model, f):
    q = path(f, "pending")
    model.save_weights(str(q))
    q.replace(path(f))
    return digest(path(f))


def fit(arm):
    seal()
    check(
        not path(arm).exists()
        and not path(arm, "first").exists()
        and not votes(arm).exists()
        and not (RESULTS / (name(arm) + ".csv")).exists()
    )
    model, signature, count = start()
    (pilot,) = table("lobelia_pilot")
    check(signature == pilot["init"] and count == int(pilot["parameters"]))
    p = panel("train")
    dev = panel("dev")
    train = dataset("train")
    validation = dataset("dev")
    plans = list(schedule(train, p))
    epochs = sum(z for _, z in plans)
    y_train = labels(train)
    present = epochs.sum(1) > 0
    check(len(plans) == EPOCHS and (epochs[:, 0] == 0).all() and (epochs[present, 1:] == 2).all())
    check(
        len(y_train) == 5832
        and present.sum() == 5740
        and (y_train >= 0).sum() == 5724
        and (y_train[~present] < 0).all()
    )
    total = sum(len(jobs) for jobs, _ in plans)
    print(arm, signature, count, total, flush=True)
    opt = optim.AdamW(learning_rate=1.0e-4, weight_decay=0.01)
    step = nn.value_and_grad(model, criterion)
    updates = 0
    best = None
    sha = None
    winners = None
    trace = sha256()
    rows = []
    for epoch, (jobs, _) in enumerate(plans, 1):
        tic = clock()
        model.train()
        seen = eligible = padded = words = pairs = 0
        cost = maximum = 0.0
        for j, job in enumerate(jobs):
            for v in job[:2]:
                trace.update(v.astype("<i4").tobytes())
            opt.learning_rate = rate(updates, total)
            x, y, m, v, a = prepare(p, job, arm)
            value, g = step(model, x, y, m, v, a)
            g, norm = optim.clip_grad_norm(g, 1.0)
            opt.update(model, g)
            n = v.sum()
            mx.eval(value, norm, model.parameters(), opt.state, n)
            loss = float(value)
            size = float(norm)
            check(np.isfinite(loss + size) and size >= 0, (arm, epoch, j, loss, size))
            maximum = max(maximum, size)
            seen += len(job[1])
            eligible += int((job[1] >= 0).sum())
            padded += x[0].size
            words += int(p.length[job[0]].sum())
            pairs += int(n)
            cost += len(y) * loss
            updates += 1
            if j % 100 == 0 or j + 1 == len(jobs):
                print(
                    "train",
                    arm,
                    epoch,
                    j + 1,
                    len(jobs),
                    round(cost / seen, 6),
                    round(maximum, 4),
                    round(clock() - tic, 2),
                    mx.get_peak_memory(),
                    flush=True,
                )
        end = clock()
        check(seen == 5740 and eligible == 5724)
        scores, fee = infer(model, dev)
        z = parameters(model)
        row = dict(
            arm=arm,
            epoch=epoch,
            seed=SEED,
            init=signature,
            params=count,
            training_rows=len(train),
            all_unsupported=len(train) - seen,
            seen=seen,
            supported=eligible,
            pairs=pairs,
            steps=len(jobs),
            schedule=trace.hexdigest(),
            tokens=words,
            padded=padded,
            training=end - tic,
            loss=cost / seen,
            maxnorm=maximum,
            dev_padded=fee,
            dev_time=clock() - end,
            **dev_score(scores, validation),
        )
        improved = best is None or choice(row) > choice(best)
        if improved:
            sha = record(model, arm)
            best = row
            winners = scores
            if epoch == 1:
                path(arm, "first").write_bytes(path(arm).read_bytes())
        rows.append(
            dict(
                row,
                saved=int(improved),
                sha=sha,
                trained=z,
                scores=sha256(scores.tobytes()).hexdigest(),
                peak=mx.get_peak_memory(),
            )
        )
        print(
            "selection",
            arm,
            epoch,
            choice(row),
            improved,
            row["coarse"],
            row["middle"],
            row["fine"],
            flush=True,
        )
    check(updates == total and digest(path(arm)) == sha and winners is not None)
    check(
        sum(r["pairs"] for r in rows) == 2 * sum(int(t["eligible"]) for t in table("lobelia_marks"))
    )
    save(votes(arm), dict(logits=winners))
    write(name(arm), rows)


def verify(arm):
    seal()
    dev = panel("dev")
    raw = dataset("dev")
    rows = stored(arm)
    for source in ("first", "best"):
        model, _, _ = start()
        row = reopen(arm, model, source)
        scores, fee = infer(model, dev, SEED + 13)
        check(
            sha256(scores.tobytes()).hexdigest() == row["scores"] and fee == int(row["dev_padded"])
        )
        check(all(str(v) == row[k] for k, v in dev_score(scores, raw).items()))
        if source == "best":
            check(votes(arm).exists())
            save(votes(arm), dict(logits=scores))
        print("verified", arm, source, row["epoch"], choice(row), row["sha"], flush=True)
        del model
    if arm != ARMS[0]:
        for q, r in zip(stored(ARMS[0]), rows, strict=True):
            for k in (
                "seed",
                "init",
                "params",
                "epoch",
                "steps",
                "schedule",
                "training_rows",
                "all_unsupported",
                "seen",
                "supported",
                "tokens",
                "padded",
                "pairs",
                "dev_padded",
            ):
                check(q[k] == r[k])


if __name__ == "__main__":
    act, method = sys.argv[1:]
    {"fit": fit, "verify": verify}[act](method)
