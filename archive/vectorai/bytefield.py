"""Reversible mapping for arbitrary bytes. This is a control, never a promise of gain."""

import numpy as np
import zstandard as zstd


def map_bytes(data):
    """On [i,i+1), use the forward modular step from the previous byte."""
    b = np.frombuffer(data, dtype=np.uint8)
    steps = np.diff(b, prepend=np.uint8(0)).tobytes()
    return zstd.ZstdCompressor(level=19).compress(steps)


def unmap_bytes(code):
    """Integrate from zero and retain the low eight bits at each integer time."""
    raw = zstd.ZstdDecompressor().decompress(code)
    return np.cumsum(np.frombuffer(raw, dtype=np.uint8), dtype=np.uint8).tobytes()
