"""Run one public family member without the writer, embedding, questions or test labels."""

import io
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import assets, packet, tree
from .reader import SIZE

FILES = (
    "__init__.py",
    "equation.py",
    "reader.py",
    "packet.py",
    "tree.py",
    "attributes.py",
    "words.py",
)
RUN = 'import sys; sys.path.insert(0,"."); from machine.reader import main; main()'


class Client:
    def __init__(self, process, code):
        self.p = process
        self.code = code

    def request(self, wire):
        self.p.stdin.write(SIZE.pack(len(wire)))
        self.p.stdin.write(wire)
        self.p.stdin.flush()
        size = self.p.stdout.read(SIZE.size)
        if not size:
            raise RuntimeError(self.p.stderr.read().decode())
        buf = self.p.stdout.read(SIZE.unpack(size)[0])
        with np.load(io.BytesIO(buf), allow_pickle=False) as dat:
            return dict(dat)

    def decode(self, wire):
        if wire[:4] == tree.MAGIC:
            code = f"tree-{packet.BASE.unpack_from(wire)[2]:02d}"
            start = tree.prefix(wire)
        else:
            d, _, _, _ = packet.read(wire)
            code = d.code
            start = packet.prefix(wire)
        if code != self.code:
            raise ValueError("Wrong public reader")
        # No suffix leaves the client until the first response has been returned.
        first = self.request(start)
        second = self.request(wire)
        if "prefix" not in first or "z" not in second:
            raise ValueError("Reader did not return both responses")
        return {**first, **second, "prefix_bytes": len(start)}


@contextmanager
def worker(code):
    here = Path(__file__).parent
    with tempfile.TemporaryDirectory(prefix="va-design-") as tmp:
        root = Path(tmp)
        (root / "machine").mkdir()
        for name in FILES:
            shutil.copyfile(here / name, root / "machine" / name)
        shutil.copyfile(here.parent / "interpreter.py", root / "interpreter.py")
        shutil.copyfile(assets.path(code, "reader"), root / "shared.npz")
        shutil.copyfile(assets.word_head(), root / "words.npz")
        shutil.copyfile(assets.head(), root / "reader.npy")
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
                yield Client(p, code)
            finally:
                p.stdin.close()
                if p.wait(timeout=30):
                    err = p.stderr.read().decode()
                    if err:
                        raise RuntimeError(err)
