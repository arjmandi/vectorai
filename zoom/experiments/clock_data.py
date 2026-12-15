"""Build the common spectral index of the 20-stream edition. No labels are loaded."""

import sys
import time

import numpy as np

from src.book_heat import Heat
from src.data import CACHE
from src.static_tables import Table

from .common import write
from .dictionary_fetch import HOME
from .hop_data import titles
from .volume_data import full

FOLDER = CACHE / "clock"


def source():
    enc = Table(HOME / "sse", "sse")
    questions, blocks = [], []
    partition = []
    for j in titles("test"):
        text = full(j)
        d = enc.encode(text["docs"])
        q = enc.encode(text["questions"], True)
        blocks.append(d)
        questions.append(q)
        partition.append([j, len(d), len(q)])
    return np.concatenate(blocks), np.concatenate(questions), np.asarray(partition)


def synthetic(n=2**20, d=64, count=32):
    rng = np.random.default_rng(90732819)
    z = np.geomspace(1.0, 0.026, d).astype("f")
    rows = rng.normal(size=(d, d))
    frame = np.linalg.qr(rows)[0].astype("f")

    def draw(n):
        v = np.empty((n, d), "f")
        for t in range(0, n, 65536):
            h = rng.standard_normal((min(n - t, 65536), d), dtype="f")
            h[:, :4] += 0.55
            a = (h * z) @ frame
            v[t : t + len(a)] = a / np.linalg.norm(a, axis=1, keepdims=True)
        return v

    return draw(n), draw(count), np.array([[-1, n, count]])


def build(key):
    start = time.perf_counter()
    d, q, parts = (
        source() if key == "library" else synthetic() if key == "large" else synthetic(4096, 64, 16)
    )
    a = time.perf_counter()
    heat = Heat.from_rows(d)
    b = time.perf_counter()
    FOLDER.mkdir(exist_ok=True, parents=True)
    loc = FOLDER / f"{key}.npy"
    z = np.lib.format.open_memmap(loc, mode="w+", shape=d.shape, dtype="d")
    worst = 0.0
    high = 0.0
    total = d.shape[0]
    for j in range(0, total, 32768):
        block = d[j : j + 32768].astype("d") @ heat.modes
        z[j : j + len(block)] = block
        high = max(high, float(np.linalg.norm(block, axis=1).max()))
        worst = max(worst, float(abs(block @ heat.modes.T - d[j : j + len(block)]).max()))
    z.flush()
    w = q.astype("d") @ heat.modes
    small = FOLDER / f"{key}.npz"
    np.savez(small, r=heat.rates, q=w, parts=parts)
    elapsed = time.perf_counter()
    stats = dict(
        collection=key,
        rows=total,
        cols=d.shape[1],
        questions=len(w),
        editions=len(parts),
        gram=total**2,
        scale=heat.scale,
        smallest=heat.rates[-1],
        entropy_rank=1.0 / np.sum((heat.rates / heat.rates.sum()) ** 2),
        maxnorm=high,
        reconstruction=worst,
        build=a - start,
        factor=b - a,
        rotate=elapsed - b,
        total=elapsed - start,
        projected=loc.stat().st_size,
        side=small.stat().st_size,
        transform=heat.modes.nbytes,
    )
    print(stats, flush=True)
    write(f"clock_index_{key}", [stats])
    write(f"clock_rates_{key}", [dict(mode=k, rate=float(x)) for k, x in enumerate(heat.rates)])


def read(key):
    with np.load(FOLDER / f"{key}.npz") as f:
        return np.load(FOLDER / f"{key}.npy", mmap_mode="r"), f["r"], f["q"], f["parts"]


if __name__ == "__main__":
    for key in sys.argv[1:]:
        assert key in ("library", "large", "smoke")
        build(key)
