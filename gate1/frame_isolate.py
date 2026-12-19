"""Pass the complete record and training-only assets across a process boundary."""

import io
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from particles_data import HEAD, LIFT, asset

MODULES = (
    "frame_code",
    "word_prefix",
    "particles",
    "particles_mlx",
    "record",
    "modulated",
    "partition",
    "lexical_read",
    "frame_read",
)
RUNNER = 'import sys; sys.path.insert(0,"."); import frame_read; frame_read.main()'


def run(wire, table=None):
    here = Path(__file__).parent
    with tempfile.TemporaryDirectory(prefix="va-frame-") as tmp:
        root = Path(tmp)
        for mod in MODULES:
            name = mod + ".py"
            shutil.copyfile(here / name, root / name)
        shutil.copyfile(asset(LIFT), root / "lift.npz")
        shutil.copyfile(asset(HEAD), root / "reader.npy")
        (root / "data.bin").write_bytes(wire)
        if table is not None:
            shutil.copyfile(table, root / "table.npy")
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
        stream = io.BytesIO(result.stdout)
        arrays = [np.load(stream, allow_pickle=False) for _ in range(3)]
        assert not stream.read(1)
        return (*arrays, inputs)
