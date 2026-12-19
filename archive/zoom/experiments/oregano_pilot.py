"""Verify the structured calculation before neural fitting, including repeated device updates."""

import sys

import mlx.core as mx
import numpy as np

from src.almond_fit import SEED
from src.almond_net import initial as old
from src.almond_net import predict as previous
from src.guten import check
from src.oregano import ARMS, batch, dataset
from src.oregano_net import Trainer, initial, losses, objective, predict
from src.oregano_reference import reference
from src.sumac_data import table
from src.velocity_store import check_seals

from .common import write


def seal():
    check_seals(
        "OREGANO-PLAN",
        "OREGANO-DATA",
        "OREGANO-INPUT-CODE",
        "OREGANO-INPUTS",
        "OREGANO-NET",
        "OREGANO-PILOT-CODE",
        "ALMOND-NET",
        "CUMIN-TRAINED",
    )
    mx.set_cache_limit(160 * 1024**2)
    mx.random.seed(SEED)


def cases(train):
    by_size = np.argsort([s.size for s in train], kind="stable")
    by_count = np.argsort([-int(s.k.max()) for s in train], kind="stable")
    return (
        by_size[:6],
        by_size[-6:],
        by_count[:6],
        by_count[80:86],
        by_size[len(train) // 2 : len(train) // 2 + 6],
        by_count[200:206],
    )


def compare(train):
    base = old(mx.float16)[0]
    net = initial(mx.float16)[0]
    rng = np.random.default_rng(SEED)
    for i, ix in enumerate(cases(train)):
        x, y = batch(train, ix)
        h = tuple(map(mx.array, x))
        valid = x[2].reshape(*y[0].shape[:3])
        z = np.asarray(predict(net, h))
        orig = np.asarray(previous(base, h))
        diff = np.abs(z[valid, :2] - orig[valid]).max()
        check(np.array_equal(z[..., :2], z[..., 2:4]) and not z[..., 4:].any())
        padded = batch(train, ix, minimum=288)[0]
        added = np.asarray(predict(net, tuple(map(mx.array, padded))))[:, :, : z.shape[2]]
        change = np.abs(added[valid] - z[valid]).max()
        noise = np.where(x[2], x[0], 9191)
        masked = np.asarray(predict(net, tuple(map(mx.array, (noise, x[1], x[2])))))
        hidden = np.abs(masked[valid] - z[valid]).max()
        given = tuple(map(mx.array, y))
        residual = max(
            np.abs(reference(z, *y, w) - np.asarray(losses(mx.array(z), *given, w))).max()
            for w in (True, False)
        )
        # Smooth random logits avoid nondifferentiable clip thresholds in a centered check.
        v = rng.uniform(-1, 1, z.shape).astype("f")
        probe = rng.normal(size=z.shape)
        weight = np.where((y[2] > 1).any(1), 3.0, 1.0)
        delta = 1e-5
        a, b = [reference(v + side * probe, *y) for side in (-delta, delta)]
        gap = 0.0
        for j, mode in enumerate(ARMS):
            expected = np.average(b[j] - a[j], weights=weight) / (2 * delta)
            gradient = mx.grad(lambda t, given=given, mode=mode: objective(t, *given, mode))(
                mx.array(v)
            )
            g = np.asarray(gradient)
            check(np.isfinite(g).all() and not g[~valid].any())
            gap = max(gap, abs((g * probe).sum() - expected))
        row = dict(
            batch=i,
            n=len(ix),
            width=z.shape[2],
            count=int(y[2].max()),
            visible=int(valid.sum()),
            shifted=float(change),
            hidden=float(hidden),
            old=float(diff),
            loss=float(residual),
            derivative=float(gap),
        )
        print("checked", row, flush=True)
        check(change < 0.25 and hidden == 0 and diff < 0.05 and residual < 2e-5 and gap < 3e-5)
        yield row


def steps(train):
    steps = cases(train)
    out = []
    for arm in ARMS:
        trial = []
        for repeat in range(2):
            mx.random.seed(SEED)
            net = Trainer(arm, len(steps))
            records = []
            for j, ix in enumerate(steps):
                loss, norm, g, h = net.update(j, *batch(train, ix), receipt=True)
                records.append(dict(arm=arm, step=j + 1, loss=loss, norm=norm, gradient=g, model=h))
                print("updated", arm, repeat, j + 1, loss, norm, h, flush=True)
            if repeat:
                check(trial == records)
            else:
                trial = records
                out.extend(records)
            del net
            mx.clear_cache()
    return out


def run(action):
    check(action in ("export", "verify"))
    seal()
    if action == "verify":
        check_seals("OREGANO-PILOT")
    train, _, rows = dataset()
    check(table("oregano_inputs") == [{k: str(v) for k, v in row.items()} for row in rows])
    parity = list(compare(train))
    steps_out = steps(train)
    for name, value in (("parity", parity), ("pilot", steps_out)):
        key = "oregano_" + name
        if action == "export":
            write(key, value)
        check(table(key) == [{k: str(v) for k, v in row.items()} for row in value])
        print("verified", action, key, len(value), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
