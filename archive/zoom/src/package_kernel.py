"""Compile the exact discrete prefix solver on demand."""

import importlib.util
import os
import subprocess
import sys
import sysconfig
from functools import lru_cache

from .data import CACHE, ROOT


@lru_cache(maxsize=2)
def kernel(law=False):
    import pybind11

    CACHE.mkdir(exist_ok=True)
    name = "_package_law" if law else "_package_path"
    file = CACHE / (name + sysconfig.get_config_var("EXT_SUFFIX"))
    src = ROOT / "native" / (name[1:] + ".cpp")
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
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
