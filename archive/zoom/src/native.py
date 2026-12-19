"""Build the small numerical extensions on demand outside the release tree."""

import importlib.util
import os
import re
import subprocess
import sys
import sysconfig
from functools import lru_cache

from .data import CACHE, ROOT


def latest_source(src):
    """Include nested local dependencies when deciding whether to reuse a build."""
    seen = set()
    stack = [src.resolve()]
    latest = 0
    while stack:
        path = stack.pop()
        if path in seen:
            continue
        seen.add(path)
        latest = max(latest, path.stat().st_mtime_ns)
        for name in re.findall(r'^\s*#\s*include\s+"([^"]+)"', path.read_text(), re.M):
            stack.append((path.parent / name).resolve())
    return latest


@lru_cache(maxsize=None)
def extension(module):
    import pybind11

    if not module.isidentifier() or module.startswith("_"):
        raise ValueError("Invalid extension name")
    CACHE.mkdir(exist_ok=True)
    name = "_" + module
    file = CACHE / (name + sysconfig.get_config_var("EXT_SUFFIX"))
    src = ROOT / "native" / (module + ".cpp")
    if not file.exists() or file.stat().st_mtime_ns < latest_source(src):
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
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    return lib
