"""Run a reader from a fresh directory, a sanitized environment and declared inputs."""

import io
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from interpreter import Response
from record import Payload

BOOT = """
import sys
sys.path.insert(0, ".")
import reader, io
reader.np.savez(io.BytesIO(), dummy=1)
reader.np.random.default_rng(85531)
from pathlib import Path
import os
root = Path.cwd()
def audit(event, args):
    if event == 'open':
        target = args[0]
        if isinstance(target, (str, bytes, os.PathLike)):
            file = Path(os.fsdecode(target)).resolve()
            if file.parent != root:
                raise RuntimeError(f'Undeclared read {file.name}')
    if event in ('os.system', 'subprocess.Popen', 'socket.connect'):
        raise RuntimeError('No external processes or network for the reader')
sys.addaudithook(audit)
reader.main()
"""


def isolated(wire, *, q=None, decoder=None, requests=None, public=None, mode="full"):
    s = Payload(wire).spec
    if mode not in ("full", "drive", "no_feedback", "no_space"):
        raise ValueError("Unknown intervention")
    here = Path(__file__).parent
    with tempfile.TemporaryDirectory(prefix="vde-") as directory:
        root = Path(directory)
        for name in ("reader.py", "record.py", "interpreter.py"):
            shutil.copyfile(here / name, root / name)
        (root / "record.vde").write_bytes(wire)
        if s.groups == 12:
            if q is None or any(x is not None for x in (decoder, requests, public)):
                raise ValueError("Invalid attention interface")
            np.save(root / "query.npy", q, allow_pickle=False)
        else:
            if q is not None or decoder is None or requests is None:
                raise ValueError("Invalid semantic interface")
            np.save(root / "decoder.npy", decoder, allow_pickle=False)
            if public is not None:
                np.save(root / "public.npy", public, allow_pickle=False)
            if not all(isinstance(t, str) and type(p) is int for t, p in requests):
                raise TypeError("Only question text and prefix length are allowed")
            (root / "requests.json").write_text(json.dumps(requests))
        env = {
            k: "1"
            for k in (
                "VECLIB_MAXIMUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
            )
        }
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-c", BOOT, mode], capture_output=True, env=env, cwd=root
        )
        if result.returncode:
            raise RuntimeError(result.stderr.decode())
        with np.load(io.BytesIO(result.stdout), allow_pickle=False) as data:
            pred = [Response(word, tuple(ids)) for word, ids in json.loads(data["answers"].item())]
            return data["z"], pred, json.loads(data["inputs"].item())
