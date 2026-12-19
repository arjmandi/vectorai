"""Static and continuous standalone readers. Receives a byte stream, no source states."""

import encodings.cp437  # noqa:F401
import io
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

from . import packet, tree
from .attributes import infer
from .equation import restore
from .words import predict

SIZE = struct.Struct("<I")


def restore_packet(data, w, **kwargs):
    if data[:4] == tree.MAGIC:
        return tree.read(data, w["table"])
    return restore(data, w, **kwargs)


def read(data, w, head, words, **kwargs):
    start = time.perf_counter()
    first, z = restore_packet(data, w, **kwargs)
    finish = time.perf_counter()
    if not np.isfinite(z).all() or not np.isfinite(first).all():
        raise ValueError("Invalid solution")
    fields, _ = infer(z, head)
    if len(data) == packet.BASE.size + packet.BASE.unpack_from(data)[7]:
        return dict(prefix=fields, prefix_s=finish - start)
    early, confidence = infer(first, head)
    slots = predict(z, words)
    return dict(
        z=z,
        fields=fields,
        early=early,
        confidence=confidence,
        slots=slots,
        solve_s=finish - start,
        read_s=time.perf_counter() - start,
    )


def main():
    np.savez(io.BytesIO(), dummy=1)
    root = Path.cwd()

    def audit(event, args):
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            if Path(os.fsdecode(args[0])).resolve().parent != root:
                raise RuntimeError("Attempted undeclared access")
        if event in ("subprocess.Popen", "os.system", "socket.connect"):
            raise RuntimeError("Unexpected external access")

    sys.addaudithook(audit)
    head = np.load("reader.npy", allow_pickle=False)
    with np.load("words.npz", allow_pickle=False) as data:
        words = dict(data)
    with np.load("shared.npz", allow_pickle=False) as data:
        w = dict(data)
    while True:
        size = sys.stdin.buffer.read(SIZE.size)
        if not size:
            return
        n = SIZE.unpack(size)[0]
        if n > 2**23:
            raise ValueError("Oversized packet")
        wire = sys.stdin.buffer.read(n)
        if len(wire) != n:
            raise ValueError("Truncated input")
        out = io.BytesIO()
        np.savez(out, **read(wire, w, head, words))
        sys.stdout.buffer.write(SIZE.pack(out.tell()))
        sys.stdout.buffer.write(out.getbuffer())
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
