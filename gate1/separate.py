"""Isolated interface for exploratory readers. Only copy declared modules and assets."""

import io
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from interpreter import Response

RUNNER = r"""
import sys, os, io, json
from pathlib import Path
sys.path.insert(0,".")
import numpy as np
from interpreter import answer,decode
import extension
np.savez(io.BytesIO(), dummy=1)
np.random.default_rng(85531)
root=Path.cwd()
def audit(event,args):
    if event=="open" and isinstance(args[0],(str,bytes,os.PathLike)):
        if Path(os.fsdecode(args[0])).resolve().parent!=root:
            raise RuntimeError("Attempted undeclared access")
    if event in ("os.system","subprocess.Popen","socket.connect"):
        raise RuntimeError("No subprocesses or network at read time")
sys.addaudithook(audit)
wire=Path("data.bin").read_bytes()
query=Path("q.npy").exists()
shared=dict(np.load("public.npz",allow_pickle=False)) if Path("public.npz").exists() else {}
if query:
    q=np.load("q.npy",allow_pickle=False)
    z=np.concatenate([extension.solve(wire,q[j:j+256],**shared) for j in range(0,len(q),256)])
    answers=[]
else:
    z=extension.solve(wire,**shared)[0]
    decoder=np.load("decoder.npy",allow_pickle=False)
    facts=decode(z,decoder)
    answers=[answer(facts,s,n) for s,n in json.loads(Path("requests.json").read_text())]
if not np.isfinite(z).all():
    raise ValueError("Invalid endpoint")
np.savez(sys.stdout.buffer,z=z,answers=json.dumps(answers))
"""


def run(wire, extension, *, q=None, decoder=None, requests=None, public=None, extra=()):
    if q is None and (requests is None or decoder is None):
        raise ValueError("Need public semantic requests")
    if q is not None and (requests is not None or decoder is not None):
        raise ValueError("Do not mix interfaces")
    here = Path(__file__).parent
    with tempfile.TemporaryDirectory(prefix="vde-") as work:
        root = Path(work)
        for file in ("record.py", "interpreter.py", *extra):
            shutil.copyfile(here / file, root / file)
        shutil.copyfile(here / extension, root / "extension.py")
        (root / "data.bin").write_bytes(wire)
        if public is not None:
            np.savez(root / "public.npz", **public)
        if q is not None:
            np.save(root / "q.npy", q, allow_pickle=False)
        else:
            if not all(isinstance(s, str) and type(p) is int for s, p in requests):
                raise TypeError("Only question text and prefix length are allowed")
            (root / "requests.json").write_text(json.dumps(requests))
            np.save(root / "decoder.npy", decoder, allow_pickle=False)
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
            pred = [Response(w, tuple(ids)) for w, ids in json.loads(data["answers"].item())]
            return data["z"], pred, inputs
