"""Launch a dedicated relation reader with only public calibration files in its working tree."""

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
    "relation_wire",
    "relation_order",
    "relation_reader",
)
ENTRY = 'import sys;sys.path.insert(0,".");import relation_reader;relation_reader.main()'


FULL = ("relation_law", "relation_attention", "relation_static", "relation_head", "relation_full")
FULL_ENTRY = 'import sys;sys.path.insert(0,".");import relation_full;relation_full.main()'


def shared(complete=False):
    yield from assets()
    s = json.loads(turn_public.SPEC.read_text())
    yield verify(turn_public.BANK, s[turn_public.BANK.name]["sha256"])
    yield verify(turn_train.BANK, json.loads(turn_train.SPEC.read_text())["sha256"])
    meta = json.loads(turn_neural_fit.SPEC.read_text())["rates"]
    for b in turn_train.RATES:
        yield verify(turn_neural_fit.path(b), meta[str(b)]["sha256"])

    if complete:
        import relation_fit
        import relation_order_fit
        import relation_static_fit

        for path, spec in (
            (relation_fit.BANK, relation_fit.PIN),
            (relation_static_fit.BANK, relation_static_fit.SPEC),
            (relation_order_fit.BANK, relation_order_fit.SPEC),
        ):
            yield verify(path, json.loads(spec.read_text())["sha256"])


@contextmanager
def worker(complete=False):
    with tempfile.TemporaryDirectory(prefix="va-relation-") as work:
        root = Path(work)
        for src in shared(complete):
            os.symlink(src.resolve(), root / src.name)
        for mod in (*PUBLIC, *EXTRA, *(FULL if complete else ())):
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
            [sys.executable, "-I", "-B", "-c", FULL_ENTRY if complete else ENTRY],
            cwd=root,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as proc:
            try:
                yield Access(proc, "relation")
            finally:
                proc.stdin.close()
                if proc.wait(timeout=45):
                    reason = proc.stderr.read().decode()
                    if reason:
                        raise RuntimeError(reason)
