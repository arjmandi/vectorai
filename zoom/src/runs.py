"""Pay explicitly for new sentences, new words and optional fragmentation."""

import importlib.util
import os
import subprocess
import sys
import sysconfig
from functools import lru_cache

import numpy as np

from .data import CACHE, ROOT


@lru_cache(maxsize=1)
def kernel():
    import pybind11

    CACHE.mkdir(exist_ok=True)
    file = CACHE / ("_runs" + sysconfig.get_config_var("EXT_SUFFIX"))
    src = ROOT / "native/runs.cpp"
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
    spec = importlib.util.spec_from_file_location("_runs", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compile_runs(loc, edges, mass, budgets, words=None, penalty=0.0, opening=0):
    x = np.asarray(loc)
    bounds = np.asarray(edges)
    if (
        x.ndim != 2
        or x.dtype.kind not in "iu"
        or bounds.ndim != 1
        or bounds.size < 2
        or bounds[0] != 0
        or (np.diff(bounds) < 5).any()
        or (x < 2).any()
        or (x >= bounds[-1] - 2).any()
    ):
        raise ValueError("Invalid address range")
    idx = np.searchsorted(bounds[1:], x, side="right")
    if (x < bounds[idx] + 2).any() or (x > bounds[idx + 1] - 3).any():
        raise ValueError("Cross-title source window")
    cost = np.asarray(words) if words is not None else np.ones(bounds[-1], dtype="i")
    if cost.shape != (bounds[-1],) or cost.dtype.kind not in "iu" or (cost <= 0).any():
        raise ValueError("Expected positive word lengths")
    return kernel().collect(x, idx, mass, cost, budgets, penalty, opening)
