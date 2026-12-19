"""Separate directory and process for the joint context field."""

import json
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

from factor_lab import BASE
from window_basis import FRAME, INFO
from window_data import ROOT
from window_fit import INFO as PRIOR_INFO
from window_fit import PRIOR
from window_static_fit import BANK, SPEC
from window_train import ORDER, TRACE, path

from common import verify
from machine.isolate import Client

LOCAL = (
    "window_reader",
    "window_model",
    "window_static",
    "window_wire",
    "window_head",
    "owner_code",
    "memory_code",
    "trellis",
)
CHECKPOINT = ("machine/__init__", "machine/attributes", "interpreter", "record")
RUN = 'import sys;sys.path.insert(0,".");import window_reader;window_reader.main()'


def assets():
    for src, meta in [(FRAME, INFO), (PRIOR, PRIOR_INFO), (BANK, SPEC)]:
        yield verify(src, json.loads(meta.read_text())["sha256"])
    models = json.loads(TRACE.read_text())["models"]
    for k in ORDER:
        yield verify(path(k), models[k]["sha256"])


@contextmanager
def worker(reserve=False):
    with tempfile.TemporaryDirectory(prefix="va-cross-") as work:
        root = Path(work)
        (root / "machine").mkdir()
        for src, mods in [(ROOT, LOCAL), (BASE, CHECKPOINT)]:
            for mod in mods:
                shutil.copyfile(src / (mod + ".py"), root / (mod + ".py"))
        for asset in assets():
            shutil.copyfile(asset, root / asset.name)
        if reserve:
            from reserve_fit import FILE
            from reserve_fit import INFO as receipt

            shutil.copyfile(ROOT / "reserve_wire.py", root / "reserve_wire.py")
            shutil.copyfile(
                verify(FILE, json.loads(receipt.read_text())["sha256"]), root / "reserve.npz"
            )
        env = {
            t: "1"
            for t in (
                "VECLIB_MAXIMUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
            )
        }
        with subprocess.Popen(
            [sys.executable, "-I", "-B", "-c", RUN],
            cwd=root,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as p:
            try:
                yield Client(p, "cross")
            finally:
                p.stdin.close()
                if p.wait(timeout=30):
                    err = p.stderr.read().decode()
                    if err:
                        raise RuntimeError(err)
