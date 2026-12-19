"""Only packet and public weights in an isolated temporary directory."""

import io
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
from natural_code import solve

from lexical_read import classify


def run():
    np.savez(io.BytesIO(), dummy=1)
    here = Path.cwd()

    def audit(event, args):
        if event == "open" and isinstance(args[0], (bytes, str, os.PathLike)):
            if Path(os.fsdecode(args[0])).resolve().parent != here:
                raise RuntimeError("Unexpected read")
        if event in ("os.system", "socket.connect", "subprocess.Popen"):
            raise RuntimeError("Blocked external access")

    sys.addaudithook(audit)
    with np.load("model.npz") as f:
        model = dict(f)
    with np.load("frame.npz") as f:
        frame = dict(f)
    head = np.load("head.npy")
    packet = Path("packet").read_bytes()
    start = time.perf_counter()
    x = solve(packet, model, frame)
    mid = time.perf_counter()
    z = (x - frame["origin"]) @ frame["basis"] / frame["scale"]
    ids = classify(z, head)
    end = time.perf_counter()
    np.savez(
        "output.npz",
        x=x,
        ids=ids,
        read=end - start,
        solve=mid - start,
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    run()
