"""Byte-limited restoration of one trajectory in an isolated reader process."""

import io
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

FILES = ("lexical_read.py", "record.py", "word_prefix.py", "modulated.py", "partition.py")
RUNNER = 'import sys; sys.path.insert(0,"."); import lexical_read; lexical_read.main()'


def run(wire, decoder, prior=None):
    here = Path(__file__).parent
    with tempfile.TemporaryDirectory(prefix="vde-word-") as work:
        root = Path(work)
        for file in FILES:
            shutil.copyfile(here / file, root / file)
        (root / "record.bin").write_bytes(wire)
        shutil.copyfile(decoder, root / "decoder.npy")
        if prior is not None:
            if prior.suffix not in (".npy", ".npz"):
                raise ValueError("Wrong public model")
            shutil.copyfile(prior, root / ("public" + prior.suffix))
        inputs = sorted(p.name for p in root.iterdir())
        env = {
            t: "1"
            for t in (
                "VECLIB_MAXIMUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
            )
        }
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-c", RUNNER], cwd=root, env=env, capture_output=True
        )
        if result.returncode:
            raise RuntimeError(result.stderr.decode())
        with np.load(io.BytesIO(result.stdout), allow_pickle=False) as data:
            return data["z"], data["prediction"], inputs
