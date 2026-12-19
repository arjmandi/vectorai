"""Optional vectorized implementation of src.inspection.choose."""

import ctypes
import functools
import os
import subprocess
import sys

import numpy as np

from src.data import CACHE, ROOT


@functools.cache
def library():
    cc = os.environ.get("CXX", "c++")
    suffix = "dylib" if sys.platform == "darwin" else "so"
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"inspection.{suffix}"
    flags = ["-dynamiclib"] if suffix == "dylib" else ["-shared", "-fPIC"]
    subprocess.run(
        [
            cc,
            "-std=c++17",
            "-ffp-contract=off",
            "-O3",
            *flags,
            str(ROOT / "native/inspection.cpp"),
            "-o",
            str(path),
        ],
        check=True,
    )
    mod = ctypes.CDLL(str(path))
    i = ctypes.c_int
    fp = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    ints = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    dest = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
    mod.inspect.argtypes = [i, i, i, fp, ints, fp, fp, fp, ctypes.c_double, i, dest]
    mod.inspect.restype = None
    return mod


def choose(p, signal, sensor, cost, myopic=False):
    p = np.ascontiguousarray(p, dtype="d")
    signal = np.ascontiguousarray(signal, dtype="i4")
    if not (
        p.ndim == 2
        and 0 < p.shape[1] <= 8
        and 0 < len(p)
        and p.shape == signal.shape
        and np.isfinite(p).all()
        and np.min(p) >= 0
        and np.all(p.sum(1) <= 1.0 + 1e-10)
        and np.min(signal) >= 0
        and np.max(signal) < len(sensor.other)
        and np.isfinite(cost)
        and cost >= 0
    ):
        raise ValueError("Invalid inspection data")
    out = np.empty((len(p), 3), "i8")
    r = sensor.likelihood
    args = [np.ascontiguousarray(x, dtype="d") for x in (sensor.other, r, r * sensor.utility)]
    library().inspect(*p.shape, len(r), p, signal, *args, cost, int(myopic), out)
    return out.T
