"""Continue training the same adapted encoder once, with and without the legal-span loss."""

import sys
import time
from hashlib import sha256

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

from src.laurel import HOME, SEED, STEP, TRAIN, example, save_name, schedule
from src.laurel_device import criterion, load
from src.net import Net
from src.pine_data import Train, chunks
from src.pine_reader import restore, update_keys
from src.poplar import fees
from src.poplar_device import arguments, infer
from src.rowan import check
from src.rowan_data import FIT, digest
from src.velocity_store import check_seals

from .common import write


def batch(group, ix, f, kind):
    pack, path, labels = example(group, ix, f, kind)
    x = arguments(pack, path, "both", "heat")
    y = tuple(map(mx.array, labels))
    cost = fees(pack, path, "both", "heat")
    return x, y, cost


def measure(net, tune, pilot):
    n = 64 if pilot else len(tune.book.data.ask)
    total = np.zeros(2, dtype=float)
    for ix in chunks(tune.book.data.lengths[:n]):
        x, y, _ = batch(tune, ix, 0.25, "legal")
        p = infer(net, *x)
        val = mx.stack([criterion(p, y[:4]), criterion(p, y)])
        total += np.asarray(val).astype(float) * len(ix)
    check(np.isfinite(total).all())
    return total / n


def run(kind, pilot):
    check(kind in TRAIN)
    names = FIT[:1] if pilot else FIT
    check_seals(
        "LAUREL-PLAN",
        "LAUREL-CORE",
        "LAUREL-DEVICE",
        "LAUREL-FIT-CODE",
        "POPLAR-CORE",
        "POPLAR-DEVICE",
        "POPLAR-SCORES",
        "PINE-CORE",
        "PINE-DATA",
        "PINE-READER",
        "PINE-FIT",
        *["PINE-INDEX-" + k.upper() for k in (*names, "tune")],
        *["ROWAN-FIELD-" + k.upper() for k in (*names, "tune")],
    )
    if not pilot:
        check_seals(*["LAUREL-" + s.upper() + "-PILOT" for s in TRAIN])
    mx.set_cache_limit(160 * 1024**2)
    mx.random.seed(SEED)
    HOME.mkdir(exist_ok=True, parents=True)
    file = save_name(kind, pilot)
    if file.exists() and not pilot:
        raise FileExistsError("Use a fresh destination before retraining")
    start = time.monotonic()
    net = Net("reader")
    restore(net, False)
    tune = Train.load("tune")
    pool = {name: Train.load(name) for name in names}
    jobs = schedule(pool, pilot)
    check(len(jobs) == (9 if pilot else 2332))
    weights = {k: v.astype(mx.float32) for k, v in update_keys(net.w).items()}
    keep = {k: v for k, v in net.w.items() if k not in weights}
    total = sum(t.size for t in weights.values())
    mx.eval(weights)
    scale = 32.0

    def assign(state):
        net.w = {**keep, **{k: v.astype(mx.float16) for k, v in state.items()}}

    def objective(state, x, y):
        assign(state)
        return criterion(infer(net, *x), y) * scale

    step = mx.value_and_grad(objective)
    opt = optim.AdamW(learning_rate=STEP, weight_decay=0.01, bias_correction=True)
    before = measure(net, tune, pilot)
    ready = time.monotonic() - start
    print("ready", kind, len(jobs), total, before, ready, flush=True)
    seen = loss = marked = positives = work = padded = keys = 0
    order = sha256()
    begin = time.monotonic()
    for j, (k, ix, f) in enumerate(jobs):
        order.update(k.encode())
        order.update(ix.astype("<u4").tobytes())
        order.update(np.array([f], "<f8").tobytes())
        x, y, fees0 = batch(pool[k], ix, f, kind)
        val, g = step(weights, x, y)
        grads, norm = optim.clip_grad_norm({a: v / scale for a, v in g.items()}, 1.0)
        opt.learning_rate = STEP * min(1.0, (j + 1) / 96.0) * (1.0 - 0.88 * j / len(jobs))
        weights = opt.apply_gradients(grads, weights)
        mx.eval(weights, opt.state, val, norm)
        term = float(val.item()) / scale
        magnitude = float(norm.item())
        check(np.isfinite(term + magnitude))
        loss += len(ix) * term
        seen += len(ix)
        positives += int((ix % 2 == 0).sum())
        marked += int((np.asarray(y[3])[:, 0] > 0).sum())
        work += int(fees0["mac"].sum())
        padded += int(fees0["padded_mac"].sum())
        keys += int(fees0["extra"].sum())
        if j < 2 or j % 100 == 99 or j + 1 == len(jobs):
            print(
                kind,
                j + 1,
                len(jobs),
                seen,
                round(loss / seen, 6),
                round(magnitude, 5),
                round(time.monotonic() - start, 3),
                flush=True,
            )
    elapsed = time.monotonic() - begin
    check(pilot or (seen == 74546 and positives == 37273))
    assign(weights)
    after = measure(net, tune, pilot)
    tmp = file.with_suffix(".temporary.safetensors")
    mx.save_safetensors(str(tmp), update_keys(net.w))
    tmp.replace(file)
    log = dict(
        kind=kind,
        pilot=int(pilot),
        pairs=seen,
        positives=positives,
        marked=marked,
        steps=len(jobs),
        params=total,
        seed=SEED,
        step=STEP,
        current=loss / seen,
        base_before=before[0],
        joint_before=before[1],
        base_after=after[0],
        joint_after=after[1],
        mac=work,
        padded_mac=padded,
        extra=keys,
        setup=ready,
        seconds=elapsed,
        total=time.monotonic() - start,
        order=order.hexdigest(),
        bytes=file.stat().st_size,
        sha256=digest(file),
    )
    print(log, flush=True)
    write("laurel_" + kind + ("_pilot" if pilot else "_fit"), [log])
    load(net, kind, pilot)
    check(np.max(np.abs(measure(net, tune, pilot) - after)) < 1.0e-6)
    print("verified", file.name, before, after, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], {"pilot": True, "fit": False}[sys.argv[2]])
