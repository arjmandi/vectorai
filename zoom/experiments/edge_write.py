"""Produce all pair margins in one document pass. Uses no reference labels."""

from time import perf_counter

import numpy as np
import torch

from src.data import ROOT
from src.edge_data import VERSIONS, digest, inputs
from src.edge_reader import Packing, Reader, pack

from .common import write
from .edge_fit import frozen, point


def require():
    for name in ("EDGES-READY", "EDGES-FIXED"):
        for record in (ROOT / (name + ".sha256")).read_text().splitlines():
            key, f = record.split(None, 1)
            if digest(ROOT / f) != key:
                raise ValueError(f"{name} changed after calibration")
    for version in VERSIONS:
        frozen(version)


def emit():
    require()
    torch.set_num_threads(1)
    docs = inputs("test")
    if len(docs) != 500:
        raise ValueError("Check test split")
    start = perf_counter()
    model = Reader()
    loading = perf_counter() - start
    table = []
    arrays = []
    ptr = [0]
    for i, doc in enumerate(docs):
        s = perf_counter()
        block = pack(doc, Packing())
        a = perf_counter()
        z = model(block).numpy()
        b = perf_counter()
        n = len(doc.entities)
        if z.shape != (n * (n - 1), 96) or not np.isfinite(z).all():
            raise ValueError("Invalid pair margins")
        arrays.append(z)
        ptr.append(ptr[-1] + len(z))
        table.append(
            dict(
                index=i,
                entities=n,
                pairs=len(z),
                loaded=loading if not i else 0,
                tokens=len(block.tokens),
                uncut=block.before_clip,
                clipped=int(block.before_clip > 512),
                missing=sum(not x for x in block.locations),
                encode=a - s,
                seconds=b - a,
            )
        )
        if (i + 1) % 50 == 0:
            print("test", i + 1, ptr[-1], round(b - start, 3), flush=True)
    path = point("test")
    temp = path.with_suffix(".temporary.npz")
    np.savez(temp, ptr=np.asarray(ptr, "l"), scores=np.concatenate(arrays))
    temp.replace(path)
    write("edge_write", table)


if __name__ == "__main__":
    emit()
