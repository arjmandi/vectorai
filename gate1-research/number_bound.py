"""A direction containing a digit forms its own class. Other pieces share one class."""

import numpy as np


def distance(x, y, mask):
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("Mismatched direction sequence")
    return int(np.count_nonzero((x != y) & (mask[x] | mask[y])))


def certificate(estimated, estimate_errors, base_shift, new_shift, initial, final):
    if min(estimated, estimate_errors, base_shift, new_shift) < 0:
        raise ValueError("Negative uncertainty or loss increase")
    radius = 2 * estimate_errors
    widened = radius + base_shift + new_shift
    if abs(estimated - initial) > radius or abs(estimated - final) > widened:
        raise ValueError("Numeric triangle inequality violated")
    return dict(
        estimated=estimated,
        inverse=estimate_errors,
        base_shift=base_shift,
        new_shift=new_shift,
        initial=initial,
        initial_lo=estimated - radius,
        initial_hi=estimated + radius,
        final=final,
        final_lo=estimated - widened,
        final_hi=estimated + widened,
    )
