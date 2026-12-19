"""Launch a self-contained research reader with the cased calibration assets."""

import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

from qa_isolate import Access
from relation_isolate import EXTRA, FULL, PUBLIC, shared
from surface_fit import ROOT


@contextmanager
def worker(modules, entry):
    if entry not in modules or not all(m.isidentifier() for m in modules):
        raise ValueError("Invalid reader module")
    source = f'import sys;sys.path.insert(0,".");import {entry};{entry}.main()'
    with tempfile.TemporaryDirectory(prefix="va-development-") as work:
        root = Path(work)
        for src in shared(True):
            os.symlink(src.resolve(), root / src.name)
        for mod in (*PUBLIC, *EXTRA, *FULL, *modules):
            shutil.copyfile(ROOT / f"{mod}.py", root / f"{mod}.py")
        env = dict(
            HF_HUB_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
            VECLIB_MAXIMUM_THREADS="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
        )
        with subprocess.Popen(
            [sys.executable, "-I", "-B", "-c", source],
            cwd=root,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as proc:
            try:
                yield Access(proc, entry)
            finally:
                proc.stdin.close()
                if proc.wait(timeout=45):
                    reason = proc.stderr.read().decode()
                    if reason:
                        raise RuntimeError(reason)
