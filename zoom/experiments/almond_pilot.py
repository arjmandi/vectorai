"""Independent CPU score, scalar derivatives and repeated state checks."""

import argparse
from time import perf_counter as clock

import mlx.core as mx
import numpy as np

from src.almond_fit import ARMS, SEED, batch, dataset, diagnostics, schedule
from src.almond_net import Trainer, initial, losses, predict
from src.almond_reference import oracle
from src.caraway_reader import network
from src.cumin_train import restore
from src.guten import check
from src.sumac_data import table
from src.velocity_store import check_seals

from .common import write


def cpu(model, x):
    import torch

    with torch.inference_mode():
        out = model(
            input_ids=torch.tensor(x[0], dtype=torch.long),
            token_type_ids=torch.tensor(x[1], dtype=torch.long),
            attention_mask=torch.tensor(x[2], dtype=torch.long),
        )
        return (
            torch.stack([out.start_logits, out.end_logits], dim=-1)
            .numpy()
            .reshape(-1, 4, x[0].shape[1], 2)
        )


def compare(data):
    net = restore(network())
    full = initial(mx.float32)[0]
    half = initial(mx.float16)[0]
    order = np.argsort([v.size for v in data], kind="stable")
    cases = (
        order[:6],
        order[len(data) // 2 : len(data) // 2 + 6],
        order[-6:],
        np.array([i for i, e in enumerate(data) if (e.pool & (e.count > 1)).any()][:6]),
    )
    out = []
    for j, ix in enumerate(cases):
        x, y = batch(data, ix)
        expected = cpu(net, x)
        valid = x[2].reshape(expected.shape[:3])
        ref = np.asarray(predict(full, tuple(map(mx.array, x))))
        z = np.asarray(predict(half, tuple(map(mx.array, x))))
        diff = np.abs(expected[valid] - ref[valid])
        close = np.abs(z[valid] - ref[valid])
        other = batch(data, ix, minimum=288)[0]
        padded = np.asarray(predict(half, tuple(map(mx.array, other))))[:, :, : z.shape[2]]
        change = np.abs(padded[valid] - z[valid])
        # Perturb every masked token. All visible states must stay identical.
        noise = np.where(x[2], x[0], 9299)
        alt = np.asarray(predict(half, tuple(map(mx.array, (noise, x[1], x[2])))))
        hidden = float(np.max(np.abs(z[valid] - alt[valid])))
        exact, grad = oracle(z, *y)
        given = tuple(map(mx.array, y))
        logits = mx.array(z)
        cost = np.asarray(losses(logits, *given))
        dv = float(np.max(np.abs(exact - cost)))
        derivatives = []
        for k in range(3):
            g = mx.grad(lambda t, k=k, given=given: losses(t, *given)[k].mean())(logits)
            derivatives.append(float(np.max(np.abs(grad[k] - np.asarray(g)))))
        row = dict(
            batch=j,
            questions=len(ix),
            width=x[0].shape[1],
            valid=int(valid.sum()),
            fp32=float(diff.max()),
            fp16=float(close.max()),
            mean=float(close.mean()),
            extra=float(change.max()),
            hidden=hidden,
            loss=dv,
            derivative=max(derivatives),
        )
        print("parity", row, flush=True)
        check(
            row["fp32"] < 0.0005
            and row["fp16"] < 0.5
            and row["mean"] < 0.05
            and row["extra"] < 0.25
        )
        check(hidden == 0 and dv < 1e-5 and max(derivatives) < 2e-6)
        out.append(row)
    return out


def steps(data):
    jobs = schedule(data, 0)
    # Include both long and short inputs without using a label.
    sizes = np.array([max(data[i].size for i in ix) for ix in jobs])
    selected = np.argsort(sizes, kind="stable")[np.linspace(0, len(sizes) - 1, 12, dtype="i")]
    order = [batch(data, jobs[i]) for i in selected]
    all_steps = []
    for mode in ARMS:
        first = []
        for trial in range(2):
            mx.random.seed(SEED)
            net = Trainer(mode, len(order))
            tick = clock()
            run = []
            for j, (x, y) in enumerate(order):
                loss, norm, g, h = net.update(j, x, y, receipt=True)
                result = dict(
                    mode=mode,
                    step=j + 1,
                    width=x[0].shape[1],
                    loss=loss,
                    norm=norm,
                    grad=g,
                    state=h,
                )
                run.append(result)
                if trial:
                    check(result == first[j], f"{mode} {j} {first[j]} {result}")
            if not trial:
                first = run
                all_steps.extend(run)
            print("trained", mode, trial, len(run), round(clock() - tick, 2), run[-1], flush=True)
            del net
    return all_steps


def output(action, key, rows):
    if action == "export":
        write("almond_" + key, rows)
    for a, b in zip(rows, table("almond_" + key), strict=True):
        check({k: str(v) for k, v in a.items()} == b)


def run(action):
    check_seals("ALMOND-NET", "ALMOND-PILOT-CODE", "CUMIN-TRAINED")
    if action == "verify":
        check_seals("ALMOND-PILOT")
    mx.set_cache_limit(160 * 1024**2)
    train, dev = dataset()
    counts = [diagnostics(train, "train"), diagnostics(dev, "check")]
    parity = compare(train)
    steps_out = steps(train)
    for key, v in (("schedule", counts), ("parity", parity), ("pilot", steps_out)):
        output(action, key, v)
    print("verified", action, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("export", "verify"))
    run(p.parse_args().action)
