"""Weighted coverage of all plausible quotation intervals."""

import importlib.util
import os
import subprocess
import sys
import sysconfig
from functools import lru_cache

import numpy as np

from .data import CACHE, ROOT

OFFSETS = np.array([(o, length) for length in range(1, 6) for o in range(6 - length)])
MODES = ("individual", "spaced", "greedy", "all", "bounded", "keep")


@lru_cache(maxsize=1)
def kernel():
    import pybind11

    CACHE.mkdir(exist_ok=True)
    file = CACHE / ("_cover" + sysconfig.get_config_var("EXT_SUFFIX"))
    src = ROOT / "native/cover.cpp"
    if not file.exists() or file.stat().st_mtime < src.stat().st_mtime:
        args = [
            os.environ.get("CXX", "c++"),
            "-O3",
            "-std=c++17",
            "-ffp-contract=off",
            "-fvisibility=hidden",
            "-shared",
            "-fPIC",
        ]
        if sys.platform == "darwin":
            args.extend(["-undefined", "dynamic_lookup"])
        args.extend(
            [
                "-I" + sysconfig.get_path("include"),
                "-I" + pybind11.get_include(),
                str(src),
                "-o",
                str(file),
            ]
        )
        subprocess.run(args, check=True)
    spec = importlib.util.spec_from_file_location("_cover", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def choose(centers, n, mass, counts=(1, 3, 5, 8), mode="bounded", start=0):
    idx = np.asarray(centers)
    if idx.ndim != 2 or idx.dtype.kind not in "iu" or (idx > 10**9).any() or (idx < 0).any():
        raise ValueError("Invalid source coordinates")
    hi = np.broadcast_to(np.asarray(n), idx.shape) - 3
    lo = np.broadcast_to(np.asarray(start), idx.shape) + 2
    if not ((lo <= hi) & (lo >= 2) & (hi <= 10**9)).all():
        raise ValueError("Invalid boundaries")
    return kernel().solve(np.clip(idx, lo, hi), lo, hi, mass, list(counts), MODES.index(mode))


def evaluate(centers, n, mass, chosen):
    """Reference score computed directly on the original documents, without a DP."""
    w = np.clip(centers, 2, n - 3) - 2
    begin = w[:, None] + OFFSETS[None, :, 0]
    end = begin + OFFSETS[None, :, 1]
    return np.sum(
        mass * np.any((chosen[:, None, None] - 2 <= begin) & (end <= chosen[:, None, None] + 3), 0)
    )
