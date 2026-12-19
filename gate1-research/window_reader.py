"""Byte-only cross-sentence deployment. A fresh request never reads another record."""

import encodings.cp437  # noqa:F401
import io
import os
import resource
import struct
import sys
import time
from pathlib import Path

import numpy as np
import window_model
import window_static
from window_head import infer
from window_wire import MAGIC, parse_wire

SIZE = struct.Struct("<I")


def dispatch(wire, h, p, nets, bank):
    if wire[:4] == MAGIC:
        m = parse_wire(wire)[0]
        return window_model.solve(wire, p, nets.get(m))
    return window_static.solve(wire, h, bank)


def main():
    np.savez(io.BytesIO(), dummy=1)
    here = Path.cwd()

    def safe(event, args):
        if event == "open" and isinstance(args[0], (bytes, str, os.PathLike)):
            if Path(os.fsdecode(args[0])).resolve().parent != here:
                raise RuntimeError("Unexpected reader input")
        if event in ("subprocess.Popen", "os.system", "socket.connect"):
            raise RuntimeError("Unexpected external access")

    if (here / "reserve.npz").exists():
        import reserve_wire
    sys.addaudithook(safe)

    def load(f):
        with np.load(f, allow_pickle=False) as a:
            return dict(a)

    h = load("frame.npz")
    p = load("prior.npz")
    p.update(center=h["center"], basis=h["basis"])
    nets = {k.stem[4:]: load(k) for k in sorted(here.glob("net-*.npz"))}
    bank = load("static.npz")
    extra = {**p, **load("reserve.npz")} if (here / "reserve.npz").exists() else None
    while width := sys.stdin.buffer.read(4):
        n = SIZE.unpack(width)[0]
        if n != 2048:
            raise ValueError("Invalid packet size")
        wire = sys.stdin.buffer.read(n)
        if len(wire) != n:
            raise ValueError("Truncated packet")
        t = time.perf_counter()
        if extra is not None and wire[:4] == reserve_wire.MAGIC:
            mode = reserve_wire.parse_wire(wire)[0]
            z = reserve_wire.solve(wire, extra, nets.get(mode))
        else:
            z = dispatch(wire, h, p, nets, bank)
        middle = time.perf_counter()
        if z.ndim != 2 or z.shape[1] != 1536 or not np.isfinite(z).all():
            raise ValueError("Invalid output")
        f, w = infer(z, h)
        out = io.BytesIO()
        np.savez(
            out,
            z=z,
            fields=f,
            slots=w,
            read_s=time.perf_counter() - t,
            solve_s=middle - t,
            reader_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        sys.stdout.buffer.write(SIZE.pack(out.tell()))
        sys.stdout.buffer.write(out.getbuffer())
        sys.stdout.buffer.flush()
        del out, z, f, w


if __name__ == "__main__":
    main()
