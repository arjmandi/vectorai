"""Forecast training and selection priorities with the same model used on check."""

import sys
import time

import numpy as np

from src.maple import forecast
from src.maple_data import Memory
from src.pine_data import HOME, chunks, forecast_file
from src.rowan import check
from src.rowan_data import FIT, Source, digest
from src.velocity_store import check_seals

from .common import write
from .maple_check import model


def run(k):
    check(k in (*FIT, "tune"))
    check_seals(
        "PINE-PLAN",
        "PINE-CORE",
        "PINE-DATA",
        "PINE-INDEX-CODE",
        "MAPLE-FIT",
        "MAPLE-CORE",
        "MAPLE-CHECK-CODE",
        "MAPLE-DATA",
        "ROWAN-CORE",
    )
    HOME.mkdir(exist_ok=True, parents=True)
    t = time.perf_counter()
    net = model()
    data = Source.make(k)
    memory = Memory.load(data)
    pos = data.ptr - np.arange(len(data.ptr))
    result = np.full((pos[-1], 5), np.nan, dtype="f")
    start = time.perf_counter()
    for ix in chunks(data.lengths, batch=64):
        args = memory.inputs(data.ask[ix], data.addr[ix])
        guess = forecast(net, args)
        i, j = np.nonzero(args[-1])
        result[pos[ix[i]] + j] = guess[i, j]
    check(
        np.isfinite(result).all()
        and np.abs(np.add.reduceat(result, pos[:-1], axis=0) - 1).max() < 0.0002
    )
    end = time.perf_counter()
    path = forecast_file(k)
    record = dict(ptr=pos, ask=data.ask, addr=data.addr, pred=result)
    if path.exists():
        with np.load(path) as f:
            check(all(np.array_equal(f[j], v) for j, v in record.items()))
    else:
        tmp = path.with_suffix(".temporary.npz")
        np.savez(tmp, **record)
        tmp.replace(path)
    row = dict(
        split=k,
        pairs=len(data.ask),
        positions=len(result),
        bytes=path.stat().st_size,
        seconds=end - start,
        elapsed=time.perf_counter() - t,
        sha256=digest(path),
    )
    write("pine_index_" + k, [row])
    print(row, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
