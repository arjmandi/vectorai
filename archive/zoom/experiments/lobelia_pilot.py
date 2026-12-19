"""Reference parity, intervention coherence and finite gradients before fitting."""

import hashlib
import sys
from time import perf_counter as clock

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten

from src.guten import check
from src.lobelia import origin, panel
from src.lobelia_net import ARMS, criterion, prepare, risks, start
from src.myrtle import rate, schedule
from src.sumac_data import table
from src.velocity_store import check_seals

from .common import write
from .lilac_inputs import dataset
from .lobelia_reference import points, reopen


def audit():
    check_seals(
        "LOBELIA-PLAN",
        "LOBELIA-FIT-PLAN",
        "LOBELIA-CORE",
        "LOBELIA-NET",
        "LOBELIA-INPUT-CODE",
        "LOBELIA-REFERENCE-CODE",
        "LOBELIA-REFERENCE",
        "LOBELIA-PILOT-CODE",
        "MYRTLE-NET",
        "EDELWEISS-DEVICE-CODE",
    )
    origin()


def parity(model, p):
    ix, ref = reopen()
    check(np.array_equal(ix, points(p)))
    values = []
    error = 0.0
    model.eval()
    for b in ix.reshape(3, 16):
        ids, mask = map(mx.array, p.inputs(b))
        z = np.asarray(model(ids, mask))
        q = np.asarray(
            model.training_views(ids, mask, mx.zeros((16, 4, ids.shape[1]), dtype=mx.bool_))
        )
        check(np.isfinite(q).all() and (q == q[:, :1]).all())
        error = max(error, float(abs(q[:, 0] - z).max()))
        values.append(z)
    z = np.concatenate(values)
    delta = abs(z - ref)
    margin = np.diff(np.sort(ref, axis=-1)[:, -2:], axis=-1).ravel()
    changes = z.argmax(-1) != ref.argmax(-1)
    print("parity", delta.max(), error, changes.sum(), flush=True)
    check(delta.max() < 0.1 and error < 0.1 and not (changes & (margin > 0.2)).any())
    return dict(
        n=len(ref),
        maximum=float(delta.max()),
        mean=float(delta.mean()),
        internal=error,
        changed=int(changes.sum()),
        secure=int((margin > 0.2).sum()),
        errors=int((changes & (margin > 0.2)).sum()),
        digest=hashlib.sha256(z.tobytes()).hexdigest(),
    )


def parameters(model):
    h = hashlib.sha256()
    for k, v in sorted(tree_flatten(model.parameters())):
        h.update(k.encode())
        h.update(np.asarray(v).tobytes())
    return h.hexdigest()


def rehearse(model, p):
    plans = list(schedule(dataset("train"), p))
    total = sum(len(t[0]) for t in plans)
    jobs = plans[0][0]
    optimizer = optim.AdamW(learning_rate=1.0e-4, weight_decay=0.01)
    step = nn.value_and_grad(model, criterion)
    updates = []
    for i, job in enumerate(jobs[:6]):
        arm = ARMS[i % len(ARMS)] if i < 5 else "localized"
        x, y, m, v, a = prepare(p, job, arm)
        model.eval()
        z = np.asarray(model(*x))
        s = np.asarray(model.training_views(*x, m))
        r = np.asarray(risks(mx.array(s), y, v))
        diff = float(abs(s[:, 0] - z).max())
        no_effect = ~np.asarray(m).any(-1)
        equal = abs((s[:, 1:] - s[:, :1])[no_effect]).max()
        check(np.isfinite(s).all() and np.isfinite(r).all() and diff < 0.1 and equal == 0)
        model.train()
        optimizer.learning_rate = rate(i, total)
        loss, g = step(model, x, y, m, v, a)
        g, norm = optim.clip_grad_norm(g, 1.0)
        optimizer.update(model, g)
        mx.eval(loss, norm, model.parameters(), optimizer.state)
        check(np.isfinite(float(loss) + float(norm)) and float(norm) > 0)
        result = dict(
            arm=arm,
            n=len(y),
            pairs=int(v.sum()),
            max_error=diff,
            masked=float(abs(s[:, 1:] - s[:, :1]).max()),
            independent=r[0],
            grouped=r[1],
            exchange=r[2],
            response=r[3],
            train_loss=float(loss),
            norm=float(norm),
            trained=parameters(model),
        )
        print(
            "update",
            i,
            arm,
            result["pairs"],
            result["max_error"],
            result["train_loss"],
            result["norm"],
            flush=True,
        )
        updates.append(result)
    return updates


def execute(act):
    check(act in ("export", "verify"))
    begin = clock()
    audit()
    p = panel("train")
    model, signature, count = start()
    r = parity(model, p)
    rows = rehearse(model, p)
    for name, value in (("pilot", [dict(parameters=count, init=signature, **r)]), ("steps", rows)):
        k = "lobelia_" + name
        if act == "export":
            write(k, value)
        check(table(k) == [{j: str(t) for j, t in row.items()} for row in value])
        print(k, "checked", flush=True)
    print("elapsed", round(clock() - begin, 3), mx.get_peak_memory())


if __name__ == "__main__":
    execute(*sys.argv[1:])
