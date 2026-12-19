"""Generate rates on previously reserved training rows. No labels enter a forward pass."""

from time import perf_counter

import numpy as np
import torch

from src.absence import HOME
from src.absence_field import Panel
from src.edge_data import digest
from src.rates_view import View

from .absence_depth import restore
from .absence_tokens import where
from .common import write
from .rates_input import layout


def path(fold):
    return HOME / f"plural-{fold}-check.npz"


def inputs(fold):
    with np.load(path(fold)) as f:
        return View.load(f)


@torch.inference_mode()
def prepare(fold):
    table = Panel.load(where(fold, "check", "joint"))
    if table.n != 84 * 128:
        raise ValueError("Check calibration split")
    model = restore(fold, 1)
    cumulative, ptr, selected = layout(table)
    w = np.full((ptr[-1], 2), np.nan, "f")
    tokens = 0
    start = perf_counter()
    for rows in table.plan(0, 3072, False):
        ids, shape, _, idx = table.bundle(rows)
        tokens += ids.numel()
        visible = shape != 0
        raw = model.answer("many", model.middle(model.start(ids, shape), visible), visible)
        mask = (shape >= 3).numpy()
        w[cumulative[idx[mask]]] = (raw - raw[:, :1]).numpy()[mask]
    s = perf_counter() - start
    if not np.isfinite(w).all():
        raise ValueError("Missing or non-finite score")
    p = path(fold)
    temp = p.with_suffix(".temporary.npz")
    np.savez(
        temp,
        ptr=ptr,
        values=w,
        left=table.data["left"][selected],
        right=table.data["right"][selected],
    )
    temp.replace(p)
    record = dict(
        fold=fold,
        n=table.n,
        tokens=len(w),
        padded=tokens,
        empty=int((np.diff(ptr) == 0).sum()),
        maximum=int(np.diff(ptr).max()),
        bytes=p.stat().st_size,
        sha256=digest(p),
        seconds=s,
    )
    print(record, flush=True)
    return record


if __name__ == "__main__":
    torch.set_num_threads(1)
    write("plural_input", [prepare(i) for i in range(10)])
