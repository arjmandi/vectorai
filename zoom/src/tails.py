"""Small records for a two-title posterior. No compiled object ships with the reader."""

import ctypes
import functools
import os
import subprocess
import sys
import time

import numpy as np

from .data import CACHE, ROOT
from .moments import rule

ORDERS = {
    "field": (1, 2, 4, 8, 16),
    "counts": (4, 8, 12, 16, 32),
    "marginal": (1,),
    "dense": (1,),
    "cascade": (4,),
    "count_cascade": (8,),
    "two_terms": (2,),
    "control": (4, 8, 16, 32),
}
RULES = {128: 8, 512: 12, 2048: 16, 8192: 22, 32768: 28, 131072: 30, 1048576: 36}
RECIPROCAL = 2.0 / (np.arange(129)[:, None] + np.arange(1, 9))


@functools.cache
def library():
    cc = os.environ.get("CXX", "c++")
    suffix = "dylib" if sys.platform == "darwin" else "so"
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"tails.{suffix}"
    flags = ["-dynamiclib"] if suffix == "dylib" else ["-shared", "-fPIC"]
    subprocess.run(
        [
            cc,
            "-std=c++17",
            "-ffp-contract=off",
            "-O3",
            *flags,
            str(ROOT / "native/tails.cpp"),
            "-o",
            str(path),
        ],
        check=True,
    )
    mod = ctypes.CDLL(str(path))
    i = ctypes.c_int
    fp = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    ints = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    mod.summarize.argtypes = [i, i, i, ints, fp, fp]
    mod.summarize.restype = None
    mod.solve_summary.argtypes = [i, i, i, ints, fp, fp, fp, ints, ctypes.c_void_p]
    mod.solve_summary.restype = None
    mod.integrate.argtypes = [i, i, fp, i, fp, ints, ctypes.c_void_p]
    mod.integrate.restype = None
    return mod


def choose(d):
    if d <= 32:
        return 3
    for degree, n in RULES.items():
        if d <= degree:
            return n
    raise ValueError("No accuracy study above 1,048,576 positions")


def tables(degree, order=None):
    idx = {}
    table = []
    for d in np.unique(degree):
        k = min(d, 8)
        f = rule(int(d), int(k), choose(d) if order is None else order)
        idx[d] = len(table)
        table.extend(
            [
                len(f.x),
                *np.c_[f.x, np.pad(f.mat, ((0, 0), (0, 8 - k)))].ravel(),
                *np.pad(f.floor, (0, 8 - k), constant_values=1.0),
                *np.pad(f.ceil, (0, 8 - k), constant_values=1.0),
            ]
        )
    if len(table) >= 2**31:
        raise ValueError("Too many lookup entries")
    meta = np.array([[d, idx[d]] for d in degree], "i4")
    return meta, np.asarray(table, "d")


class Batch:
    """Input is a list of pairs of 1-D arrays. Indices reset to zero for each pair."""

    def __init__(self, laws, order=None):
        a = []
        offsets = []
        self.size = len(laws)
        filled = 0
        for first, second in laws:
            if min(len(first), len(second)) < 1:
                raise ValueError("Two nonempty lists are required")
            offsets.append([filled, len(first), len(first) + len(second)])
            filled += len(first) + len(second)
            a.extend([first, second])
        if not (0 < self.size < 2**21) or filled >= 2**31:
            raise ValueError("Invalid batch size")
        self.prob = np.ascontiguousarray(np.concatenate(a), dtype="d")
        if (
            self.prob.ndim != 1
            or not np.isfinite(self.prob).all()
            or self.prob.min() < 1.0e-12
            or self.prob.max() > 1.0 - 1.0e-12
        ):
            raise ValueError("Inclusion probabilities must be in [1e-12, 1-1e-12]")
        self.boundaries = np.array(offsets, "i4")
        t = time.perf_counter()
        self.meta, self.table = tables(self.boundaries[:, 2], order)
        self.seconds = time.perf_counter() - t

    def writer(self, method, order, fast=False, merge=False, align=False):
        if order not in ORDERS[method]:
            raise ValueError("Unsupported code size")
        mode = list(ORDERS).index(method)
        code = np.zeros((self.size, 2, 21 + order + int(align)), "d")
        lib = library()

        def step():
            lib.summarize(
                mode + (30 if align else (20 if merge else int(fast) * 10)),
                order,
                self.size,
                self.boundaries,
                self.prob,
                code,
            )

        return step, Reader(method, order, code, self.meta, self.table, merge, align)


class Reader:
    """Holds compressed coefficients and integer metadata only. Treat buffers as immutable."""

    def __init__(self, method, order, code, meta, table, merge, align):
        self.method = method
        self.mode = list(ORDERS).index(method) + (30 if align else (20 if merge else 0))
        self.order = order
        self.code = code
        self.meta = meta
        self.table = table if method in ("field", "cascade", "two_terms") else np.zeros(1, "d")
        self.out = np.full((len(meta), 10), -1, "i4")
        self.lib = library()

    @property
    def size(self):
        return (self.code.nbytes + self.meta.nbytes) // len(self.meta)

    def query(self, intervals=None):
        if intervals is not None and (
            intervals.dtype != np.float64
            or not intervals.flags.c_contiguous
            or not intervals.flags.writeable
            or intervals.shape != (len(self.meta), 2, 18, 8)
        ):
            raise ValueError("Invalid interval destination")
        dst = None if intervals is None else intervals.ctypes.data
        self.lib.solve_summary(
            self.mode,
            self.order,
            len(self.meta),
            self.meta,
            self.table,
            self.code,
            RECIPROCAL,
            self.out,
            dst,
        )
        return self.out

    def observe(self):
        if self.method not in ("field", "counts"):
            raise ValueError("No bounds for marginal approximation")
        intervals = np.zeros((len(self.meta), 2, 18, 8), "d")
        result = self.query(intervals).copy()
        idx = []
        for pair in self.code:
            ids = np.concatenate([title[11 : 11 + int(title[0])] for title in pair]).astype(int)
            idx.append(ids)
        return result, idx, intervals
