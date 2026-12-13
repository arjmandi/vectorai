"""One fixed version of the decoder dictionary for hourly tides.

The 37 rotation pairs are the complete special-purpose shared state. No
station parameters or per-year lookup table are available to the decoder.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np

Q = 1 << 30
MAX_N = 32768
SCALE = 8
ROTATIONS = np.frombuffer(Path(__file__).with_name("rotors.bin").read_bytes(), dtype="<i4").reshape(
    37, 2
)
COEFFS = 1 + ROTATIONS.size
MODEL_BYTES = 4 + 2 * ROTATIONS.size


@lru_cache(maxsize=3)
def basis(n):
    """Integer rotations, doubled in blocks. Exactly defined across platforms."""
    if not 1 <= n <= MAX_N:
        raise ValueError("unsupported block length")
    v = np.empty((n, 37, 2), dtype=np.int64)
    v[0, :, 0], v[0, :, 1] = Q, 0
    rot = ROTATIONS.astype(np.int64)
    offset = 1
    while offset < n:
        count = min(n - offset, offset)
        c, s = rot.T
        a, b = v[:count, :, 0], v[:count, :, 1]
        v[offset : offset + count, :, 0] = (a * c - b * s + Q // 2) // Q
        v[offset : offset + count, :, 1] = (a * s + b * c + Q // 2) // Q
        rot = np.stack([(c * c - s * s + Q // 2) // Q, (2 * c * s + Q // 2) // Q], axis=1)
        offset *= 2
    v.flags.writeable = False
    return v.reshape(n, -1)


def fit(values, valid):
    """Fit once per record. The decoder only receives quantized coefficients."""
    x = basis(len(values)).astype(np.float64) / Q
    design = np.column_stack((np.ones(len(values)), x))
    # Short windows cannot resolve close frequencies. Drop poorly supported
    # directions before quantizing if their amplitudes overflow the format.
    a, b = design[valid], values[valid]
    for cutoff in (1e-4, 1e-3, 1e-2, 1e-1):
        q = np.rint(np.linalg.lstsq(a, b, rcond=cutoff)[0] * SCALE)
        if np.max(abs(q[1:])) <= 32767:
            break
    return (
        np.clip(q[:1], -(2**31), 2**31 - 1).astype("<i4").tobytes()
        + np.clip(q[1:], -32768, 32767).astype("<i2").tobytes()
    )


def predict(n, params):
    """Sample the bank of harmonic oscillators from its coded initial state."""
    if len(params) != MODEL_BYTES:
        raise ValueError("invalid harmonic parameters")
    dc = int.from_bytes(params[:4], "little", signed=True)
    coef = np.frombuffer(params[4:], dtype="<i2").astype(np.int64)
    total = basis(n) @ coef + dc * Q
    return np.clip((total + Q * SCALE // 2) // (Q * SCALE), -32767, 32767)
