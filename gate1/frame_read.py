"""Independent reader for a complete wordpiece trajectory using only one serialized record."""

import encodings.cp437  # noqa:F401
import io
import os
import sys
from pathlib import Path

import frame_code
import lexical_read
import numpy as np
import particles
import particles_mlx


def recover(wire, frame, reader, prior):
    if wire[:4] == particles.MAGIC:
        if prior is not None:
            raise ValueError("Unexpected shared model")
        state = particles_mlx.solve(wire)[0]
    elif wire[:4] == frame_code.MAGIC:
        state = frame_code.decode(wire, prior)
    else:
        state = lexical_read.decode(wire, prior)
    if state.shape[1] == 384:
        z = (state - frame["origin"]) @ frame["basis"] / frame["scale"]
        h = state
    elif state.shape[1] == 64:
        z = state
        h = frame["origin"] + (z * frame["scale"]) @ frame["basis"].T
    else:
        raise ValueError("Wrong number of hidden dimensions")
    if not np.isfinite(z).all() or not np.isfinite(h).all():
        raise ValueError("Invalid stored trajectory")
    ids = lexical_read.classify(z, reader)
    return z, h, ids


def main():
    np.savez(io.BytesIO(), dummy=1)
    np.random.default_rng(85531)
    root = Path.cwd()

    def audit(event, args):
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            if Path(os.fsdecode(args[0])).resolve().parent != root:
                raise RuntimeError("Attempted undeclared access")
        if event in ("os.system", "subprocess.Popen", "socket.connect"):
            raise RuntimeError("Unexpected process or network")

    sys.addaudithook(audit)
    with np.load("lift.npz", allow_pickle=False) as dat:
        frame = dict(dat)
    reader = np.load("reader.npy", allow_pickle=False)
    prior = np.load("table.npy", allow_pickle=False) if Path("table.npy").is_file() else None
    wire = Path("data.bin").read_bytes()
    z, h, ids = recover(wire, frame, reader, prior)
    for arr in (z, h, ids):
        with io.BytesIO() as block:
            np.save(block, arr, allow_pickle=False)
            sys.stdout.buffer.write(block.getbuffer())


if __name__ == "__main__":
    main()
