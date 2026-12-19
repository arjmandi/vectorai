"""Independent, one-record-at-a-time trajectory and public word/attribute readout."""

import encodings.cp437  # noqa:F401
import io
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import phase_static
import spectral
from machine import attributes, tree, words

LENGTH = struct.Struct("<I")


def recover(packet, prior=None):
    if packet[:4] == spectral.MAGIC:
        if prior is not None:
            raise ValueError("Spectral reader has no table")
        return spectral.solve(packet)[0]
    if packet[:4] == phase_static.MAGIC:
        return phase_static.solve(packet, prior)
    if packet[:4] == tree.MAGIC:
        end = tree.HEADER.size + tree.HEADER.unpack_from(packet)[6]
        if len(packet) < end or any(packet[end:]):
            raise ValueError("Invalid tree packet")
        return tree.read(packet[:end], prior["table"])[1]
    raise ValueError("Invalid input")


def main():
    np.savez(io.BytesIO(), dummy=1)
    np.fft.irfft(np.zeros(3, dtype=complex))  # Load NumPy FFT before restricting file reads.
    root = Path.cwd()

    def audit(event, args):
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            if Path(os.fsdecode(args[0])).resolve().parent != root:
                raise RuntimeError("Attempted undeclared access")
        if event in ("subprocess.Popen", "os.system", "socket.connect"):
            raise RuntimeError("Unexpected external access")

    sys.addaudithook(audit)
    head = np.load("reader.npy", allow_pickle=False)
    with np.load("words.npz", allow_pickle=False) as f:
        word = dict(f)
    prior = None
    if Path("prior.npz").is_file():
        with np.load("prior.npz", allow_pickle=False) as f:
            prior = dict(f)
    while True:
        size = sys.stdin.buffer.read(LENGTH.size)
        if not size:
            return
        n = LENGTH.unpack(size)[0]
        if n > 2**22:
            raise ValueError("Oversized input")
        data = sys.stdin.buffer.read(n)
        if len(data) != n:
            raise ValueError("Truncated input")
        t = time.perf_counter()
        z = recover(data, prior)
        mid = time.perf_counter()
        if z.ndim != 2 or z.shape[1] != 24 or not np.isfinite(z).all():
            raise ValueError("Invalid state")
        fields, _ = attributes.infer(z, head)
        slots = words.predict(z, word)
        end = time.perf_counter()
        with io.BytesIO() as block:
            np.savez(block, z=z, fields=fields, slots=slots, solve_s=mid - t, read_s=end - t)
            sys.stdout.buffer.write(LENGTH.pack(block.tell()))
            sys.stdout.buffer.write(block.getbuffer())
            sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
