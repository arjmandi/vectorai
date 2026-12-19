"""Position-varying orthogonal measurements, with an integer decoder schedule."""

import numpy as np
from qa_rate import schedule

MAX = 48
GRID = 1024
SEED = 426013
LEVELS = (0, 1, 2, 3, 4)
GAINS = (3, 6, 12)


def butterfly(y, levels):
    """Fixed seed, independent of all document data. Integers remain exact."""
    if levels not in LEVELS or y.ndim not in (2, 3) or y.shape[-1] != MAX:
        raise ValueError("Invalid rotation")
    n = len(y)
    y = y.reshape(n, -1, MAX)
    rng = np.random.Generator(np.random.PCG64(SEED))
    for _ in range(levels):
        order = np.argsort(rng.bit_generator.random_raw((n, MAX)), axis=1, kind="stable")
        ix = np.take_along_axis(y, order[:, None, :], axis=-1)
        a, b = ix[..., ::2], ix[..., 1::2]
        y = np.concatenate((a + b, a - b), axis=-1)
    return y


def table(gain):
    values = np.arange(-8192, 8193, dtype="f8") / GRID
    return np.clip(np.rint(256 / (1 + np.exp(-gain * values))), 1, 255).astype("i2")


def constants(p, gain=6):
    if gain not in GAINS:
        raise ValueError("Invalid reliability")
    centers = np.rint(GRID * p["expected"]).astype("i4")
    if np.max(np.abs(centers)) > 32767:
        raise ValueError("Unexpected projection magnitude")
    return dict(centers=centers.astype("i2"), cdf=table(gain))


def parameters(p, g, levels):
    x = butterfly(p["centers"][g].astype("i4"), levels).astype("i8")
    # Round the unscaled integer sum to units of one part in 1024.
    scale = 1 << 24
    multiplier = (16777216, 11863283, 8388608, 5931642, 4194304)[levels]
    t = (x * multiplier + scale // 2) // scale
    prop = p["cdf"][np.clip(t, -8192, 8192) + 8192]
    return dict(
        valid=p["valid"][g],
        hist=p["hist"][g],
        prior=p["prior"][g],
        expected=t.astype("f4") / GRID,
        prop=prop,
    )


def run(q, levels, count, *, x=None, bits=None, profile="active"):
    if (x is None) == (bits is None):
        raise ValueError("Exactly one bit direction is required")
    truth = None if x is None else butterfly(x, levels)[:, 0] >= 0.0
    return schedule(profile, np.arange(len(q["valid"])), q, count, positive=truth, bits=bits)


def ll(q, s, slope):
    signed = q["expected"] * s[:, None, :]
    return -(np.logaddexp(0.0, -slope * signed) - np.log(2.0)).sum(2)
