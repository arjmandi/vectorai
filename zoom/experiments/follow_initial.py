"""Replay the preserved first compiler in a fresh process, keeping current outputs intact."""

import hashlib
import importlib.machinery
import importlib.util
import sys
from pathlib import Path

from src.alter import DIR

from .common import write

SOURCE = Path(__file__).resolve().parents[1] / "history" / "follow_query.py.txt"
DIGEST = "85cfeb1f32ee2e5cb680198d9a1249325fd028f85bdf7457fde555cfb66012d1"


def load():
    if "src.follow_query" in sys.modules or "src.follow_live" in sys.modules:
        raise RuntimeError("Run as a standalone module")
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != DIGEST:
        raise OSError("Unverified historical compiler")
    name = "src.follow_query"
    loader = importlib.machinery.SourceFileLoader(name, str(SOURCE))
    spec = importlib.util.spec_from_loader(name, loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    loader.exec_module(module)
    return module


def outputs(key, rows):
    if key.endswith("_run"):
        write(key.removesuffix("_run") + "_initial", rows)
    elif not key.endswith("_batches"):
        raise ValueError("Unexpected report")


def main():
    before = load()
    from src.follow_live import compile_query

    from . import follow_run

    if compile_query is not before.compile_query:
        raise RuntimeError("Wrong grammar")
    if sys.argv[1:] == ["check"]:
        print("Verified first compiler", DIGEST)
        return
    if sys.argv[1:]:
        raise ValueError("No arguments to replay or check to audit")
    root = DIR / "original"
    root.mkdir(exist_ok=True)
    follow_run.DIR = root
    follow_run.write = outputs
    for arm in ("flow", "local"):
        follow_run.run(arm)


if __name__ == "__main__":
    main()
