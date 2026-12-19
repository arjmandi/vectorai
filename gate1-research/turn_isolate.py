"""Launch a dedicated cased reader with only public calibration files in its working tree."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import turn_neural_fit
import turn_public
import turn_train
from qa_isolate import Access
from surface_fit import ROOT
from surface_isolate import PUBLIC, assets

from common import verify

EXTRA = (
    "repeat_law",
    "turn_planes",
    "turn_range",
    "turn_static",
    "turn_neural",
    "turn_wire",
    "turn_reader",
)
ENTRY = 'import sys;sys.path.insert(0,".");import turn_reader;turn_reader.main()'


def shared():
    yield from assets()
    s = json.loads(turn_public.SPEC.read_text())
    yield verify(turn_public.BANK, s[turn_public.BANK.name]["sha256"])
    yield verify(turn_train.BANK, json.loads(turn_train.SPEC.read_text())["sha256"])
    meta = json.loads(turn_neural_fit.SPEC.read_text())["rates"]
    for b in turn_train.RATES:
        yield verify(turn_neural_fit.path(b), meta[str(b)]["sha256"])


@contextmanager
def worker():
    with tempfile.TemporaryDirectory(prefix="va-turn-") as work:
        root = Path(work)
        for src in shared():
            os.symlink(src.resolve(), root / src.name)
        for mod in (*PUBLIC, *EXTRA):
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
                yield Access(proc, "turn")
            finally:
                proc.stdin.close()
                if proc.wait(timeout=45):
                    reason = proc.stderr.read().decode()
                    if reason:
                        raise RuntimeError(reason)
