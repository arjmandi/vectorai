"""Separate directory and process for each eligible decoder family."""

import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

from machine import assets
from machine.isolate import Client
from phase_fit import prior

RUN = 'import sys;sys.path.insert(0,".");import phase_read;phase_read.main()'
FILES = (
    "interpreter",
    "record",
    "spectral",
    "phase_static",
    "phase_read",
    "machine/__init__",
    "machine/attributes",
    "machine/words",
    "machine/packet",
    "machine/tree",
)


@contextmanager
def worker(kind):
    here = Path(__file__).parent
    with tempfile.TemporaryDirectory(prefix="va-phase-") as work:
        root = Path(work)
        (root / "machine").mkdir()
        for mod in FILES:
            name = mod + ".py"
            shutil.copyfile(here / name, root / name)
        shutil.copyfile(assets.head(), root / "reader.npy")
        shutil.copyfile(assets.word_head(), root / "words.npz")
        if kind == "period":
            shutil.copyfile(prior(), root / "prior.npz")
        elif kind in ("tree_0", "tree_1"):
            shutil.copyfile(assets.path("tree-0" + kind[-1], "reader"), root / "prior.npz")
        elif kind != "spectral":
            raise ValueError("Unknown algorithm")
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
                yield Client(p, kind)
            finally:
                p.stdin.close()
                if p.wait(timeout=30):
                    err = p.stderr.read().decode()
                    if err:
                        raise RuntimeError(err)
