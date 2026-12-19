"""Score common narrative shortlists with one public checkpoint in each pass."""

import sys
import time

import numpy as np

from src.net import Net

from .common import write
from .hop_data import HOME, chapter, group, titles
from .hop_features import signals


def run(net, j, volume=False):
    if volume:
        from .volume_data import BASE, full

        book = full(j)
        with np.load(BASE / f"scores-{j}.npz") as f:
            order = f["full"]
        path = BASE / f"{net.name}-{j}.npz"
    else:
        book = chapter(j)
        order = signals(j)["full"]
        path = HOME / f"{net.name}-{j}.npz"
    if not path.exists():
        pairs = [
            (q, book["docs"][i])
            for q, row in zip(book["questions"], order, strict=True)
            for i in row
        ]
        batch = 12 if net.name == "ettin400" else 32
        net.t.enable_truncation(max_length=384)
        lengths = np.array([len(row.ids) for row in net.t.encode_batch(pairs)], dtype="i")
        t0 = time.perf_counter()
        vals = [
            net.batch(pairs[lo : lo + 512], n=batch, limit=384) for lo in range(0, len(pairs), 512)
        ]
        elapsed = time.perf_counter() - t0
        tmp = path.with_suffix(".temporary.npz")
        np.savez(
            tmp,
            ids=order,
            scores=np.concatenate(vals).reshape(order.shape),
            tokens=lengths.reshape(order.shape),
            seconds=elapsed,
        )
        tmp.replace(path)
    with np.load(path) as a:
        assert np.array_equal(a["ids"], order) and np.isfinite(a["scores"]).all()
        return dict(
            book=j,
            split=group(j),
            model=net.name,
            questions=len(order),
            n=order.size,
            tokens=int(a["tokens"].sum()),
            seconds=float(a["seconds"]),
        )


if __name__ == "__main__":
    volume = "--volume" in sys.argv
    tag = "volume_" if volume else "hop_"
    for name in sys.argv[1:]:
        if name == "--volume":
            continue
        assert name in ("ettin", "ettin400")
        net = Net(name)
        rows = []
        for j in titles("all"):
            rows.append(run(net, j, volume=volume))
            print(name, j, rows[-1]["n"], round(rows[-1]["seconds"], 2), flush=True)
            write(tag + name, rows)
        del net
