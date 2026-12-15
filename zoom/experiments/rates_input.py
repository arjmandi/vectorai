"""Recreate endpoint fields for the previously fitted readers. No grading here."""

import hashlib
import sys
from time import perf_counter

import numpy as np
import torch

from src.absence import HOME
from src.absence_field import Panel
from src.rates import spans

from .absence_depth import restore
from .absence_fit import restore as fixed
from .absence_tokens import where
from .common import write


def panel(mode):
    return "select" if mode == "closed" else "dev"


def path(mode, split):
    if (mode != "closed" and mode not in range(10)) or split not in (panel(mode), "test"):
        raise ValueError("Check fold")
    return HOME / f"rates-{mode}-{split}.npz"


def records(mode, split):
    with np.load(path(mode, split)) as f:
        return {k: f[k] for k in f.files}


def locations(left, right, events):
    return tuple((int(left[a]), int(right[b - 1])) for a, b in spans(events))


def layout(data):
    valid = data.data["shape"] >= 3
    cumulative = np.empty(len(valid) + 1, "i")
    cumulative[0] = 0
    np.cumsum(valid, dtype="i", out=cumulative[1:])
    ptr = cumulative[data.ptr]
    return cumulative, ptr, valid


@torch.inference_mode()
def prepare(mode, split, model, threads):
    table = Panel.load(where(mode, split, "closed" if mode == "closed" else "joint"))
    cumulative, ptr, selected = layout(table)
    w = np.full((ptr[-1], 2), np.nan, "f")
    tokens = 0
    start = perf_counter()
    for rows in table.plan(0, 4096 if mode == "closed" else 3072, False):
        ids, shape, role, idx = table.bundle(rows)
        tokens += ids.numel()
        if mode == "closed":
            raw = model(ids, shape).permute(0, 2, 1, 3)[torch.arange(len(rows)), role]
        else:
            visible = shape != 0
            raw = model.answer("many", model.middle(model.start(ids, shape), visible), visible)
        mask = (shape >= 3).numpy()
        w[cumulative[idx[mask]]] = (raw - raw[:, :1]).numpy()[mask]
    s = perf_counter() - start
    if not np.isfinite(w).all():
        raise ValueError("Missing or non-finite score")
    p = path(mode, split)
    lft = table.data["left"][selected]
    rgt = table.data["right"][selected]
    if (lft >= rgt).any():
        raise ValueError("Empty token")
    temp = p.with_suffix(".temporary.npz")
    np.savez(temp, ptr=ptr, values=w, left=lft, right=rgt)
    temp.replace(p)
    info = dict(
        mode=mode,
        split=split,
        n=table.n,
        valid_tokens=len(w),
        padded=tokens,
        empty=int((np.diff(ptr) == 0).sum()),
        maximum=int(np.diff(ptr).max()),
        bytes=p.stat().st_size,
        sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        threads=threads,
        seconds=s,
    )
    print(info, flush=True)
    return info


def main(args):
    threads = int(args[0])
    torch.set_num_threads(threads)
    for k in args[1:]:
        name = k if k == "closed" else int(k)
        model = fixed("flow", "many") if name == "closed" else restore(name, threads)
        out = [prepare(name, job, model, threads) for job in (panel(name), "test")]
        write(f"rates_{name}_input", out)


if __name__ == "__main__":
    main(sys.argv[1:])
