"""Isolated QA reader. Each request is answered from scratch."""

import json
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import qa_direct_fit
import qa_encode
import qa_fit
import qa_train
from qa_data import MODEL, READER, ROOT
from qa_reader import SIZE

from common import MINILM, verify
from machine.isolate import Client

MODULES = (
    "qa_head",
    "qa_flow",
    "qa_conditional",
    "qa_wire",
    "qa_rate",
    "qa_law",
    "qa_direct",
    "qa_reader",
)
CMD = 'import sys;sys.path.insert(0,".");import qa_reader;qa_reader.main()'


def assets():
    for name in MODEL:
        yield verify(READER / name, MODEL[name])
    yield verify(MINILM / "tokenizer.json")
    for path, spec, field in [
        (qa_encode.BASIS, qa_encode.RECEIPT, "frame_sha"),
        (qa_fit.BANK, qa_fit.RECEIPT, "sha256"),
        (qa_train.LAW, qa_train.RECEIPT, "sha256"),
        (qa_direct_fit.BANK, qa_direct_fit.SPEC, "sha256"),
    ]:
        yield verify(path, json.loads(spec.read_text())[field])


class Access(Client):
    def ask(self, wire, questions):
        payload = SIZE.pack(len(wire)) + wire + json.dumps(questions).encode()
        return self.request(payload)


@contextmanager
def worker():
    with tempfile.TemporaryDirectory(prefix="va-local-qa-") as work:
        root = Path(work)
        for src in assets():
            shutil.copyfile(src, root / src.name)
        for mod in MODULES:
            shutil.copyfile(ROOT / (mod + ".py"), root / (mod + ".py"))
        env = {
            t: "1"
            for t in (
                "VECLIB_MAXIMUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "HF_HUB_OFFLINE",
            )
        }
        env["TOKENIZERS_PARALLELISM"] = "false"
        with subprocess.Popen(
            [sys.executable, "-I", "-B", "-c", CMD],
            cwd=root,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as proc:
            try:
                yield Access(proc, "qa")
            finally:
                proc.stdin.close()
                if proc.wait(timeout=45):
                    reason = proc.stderr.read().decode()
                    if reason:
                        raise RuntimeError(reason)
