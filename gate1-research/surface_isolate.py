"""Create a clean reader directory using verified public files and reader code only."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

from qa_isolate import MODULES, Access
from surface_fit import BANK, MODEL, PIN, ROOT, WEIGHTS
from surface_regions import PIN as REGION_PIN
from surface_regions import PLANES

from common import verify

PUBLIC = (
    *MODULES,
    "surface_public",
    "surface_wire",
    "surface_field",
    "surface_map",
    "surface_reader",
)
ENTRY = 'import sys;sys.path.insert(0,".");import surface_reader;surface_reader.main()'


def assets():
    for k, v in WEIGHTS.items():
        yield verify(MODEL / k, v)
    for path, spec in ((BANK, PIN), (PLANES, REGION_PIN)):
        yield verify(path, json.loads(spec.read_text())["sha256"])


@contextmanager
def worker():
    with tempfile.TemporaryDirectory(prefix="va-byte-") as work:
        root = Path(work)
        for src in assets():
            os.symlink(src.resolve(), root / src.name)
        for mod in PUBLIC:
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
            [sys.executable, "-I", "-B", "-c", ENTRY],
            cwd=root,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as proc:
            try:
                yield Access(proc, "surface")
            finally:
                proc.stdin.close()
                if proc.wait(timeout=45):
                    reason = proc.stderr.read().decode()
                    if reason:
                        raise RuntimeError(reason)
