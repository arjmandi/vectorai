"""Fast batch solver. Each row owns disjoint candidate sites and intervals."""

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
    file = CACHE / ("_levels" + sysconfig.get_config_var("EXT_SUFFIX"))
    src = ROOT / "native/levels.cpp"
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
        tmp = file.with_name(file.name + str(os.getpid()))
        args.extend(
            [
                "-I" + sysconfig.get_path("include"),
                "-I" + pybind11.get_include(),
                str(src),
                "-o",
                str(tmp),
            ]
        )
        subprocess.run(args, check=True)
        tmp.replace(file)
    spec = importlib.util.spec_from_file_location("_levels", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compile_field(cost, siteptr, start, end, mass, edgeptr, unary=None, tol=1.0e-13, separate=True):
    """Row-local coordinates and global CSR pointers. Return prices and work diagnostics."""
    cols = []
    for a in [siteptr, start, end, edgeptr]:
        x = np.asarray(a)
        if x.ndim != 1 or (
            len(x) and (x.dtype.kind not in "iu" or x.min() < 0 or x.max() > 1_000_000_000)
        ):
            raise ValueError("Invalid address array")
        cols.append(np.ascontiguousarray(x, dtype="i"))
    if unary is None:
        unary = np.zeros(len(cost), "d")
    a, b, c, d = cols
    return kernel().batch(cost, unary, a, b, c, mass, d, tol, separate)
