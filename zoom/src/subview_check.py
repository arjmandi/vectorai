"""Interval error diagnostics on held references, separate from training and application."""

import numpy as np

from .subview import intervals


def partial(credit):
    # Fast prefix sums for the three purely additive estimates.
    prefix = np.pad(credit.cumsum(1), ((0, 0), (1, 0)))
    return np.triu(prefix[:, None, 1:] - prefix[:, :-1, None])


def zero_divide(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)


def estimates(h, d, size):
    network = intervals(h, d)
    n, k = size.shape
    whole = network[:, 0, -1]
    even = zero_divide(size, size.sum(1, keepdims=True)) * whole[:, None]
    singleton = zero_divide(h, h.sum(1, keepdims=True)) * whole[:, None]
    endpoint = h - 0.5 * (d.sum(1) + d.sum(2))
    yield "balanced", network
    for name, value in (("uniform", even), ("singleton", singleton), ("endpoint", endpoint)):
        u = partial(value)
        if not np.allclose(u[:, 0, -1], whole, rtol=1e-6, atol=2e-6):
            raise ArithmeticError("An additive control was given a different total")
        yield name, u


def compare(count, size, label, h, d, predicted):
    n, k = size.shape
    h = h.astype(float)
    d = d.astype(float)
    visible = np.arange(k) < count[:, None]
    if np.any((h < 0) | (h > 2)) or np.any(d < 0) or np.any(np.tril(d)) or np.any(h[~visible]):
        raise ArithmeticError("Incorrect field support")
    if np.any(d.sum(1) > h + 1e-6) or np.any(d.sum(2) > h + 1e-6):
        raise ArithmeticError("Misallocated flow")
    den = np.maximum(1, size.sum(1) + label["target"])
    target = (
        intervals(label["h"].astype(float), label["d"].astype(float)) * (2 / den)[:, None, None]
    )
    grade = label["grade"]
    if not np.allclose(grade, target[:, 0, -1], rtol=1e-8, atol=1.0e-10):
        raise ArithmeticError("Inconsistent training convention")
    keep = np.arange(k)[None, :] < count[:, None]
    active = np.triu(keep[:, :, None] & keep[:, None, :])
    active[np.arange(n), 0, np.maximum(0, count - 1)] = False
    num = active.sum((1, 2))
    if not np.array_equal(num, np.maximum(0, count * (count + 1) // 2 - 1)):
        raise ArithmeticError("Interval coverage")
    good = (num > 0).sum()
    weights = active / np.maximum(num, 1)[:, None, None] / max(good, 1)
    actual = partial(zero_divide(size, size.sum(1, keepdims=True)))
    for method, proposed in estimates(h, d, size):
        whole = proposed[:, 0, -1]
        if not np.allclose(whole, predicted, rtol=1e-5, atol=2e-6):
            raise ArithmeticError("Different served and graded totals")
        oracle = proposed * zero_divide(grade, whole)[:, None, None]
        oracle = np.where((whole > 0)[:, None, None], oracle, actual * grade[:, None, None])
        if not np.allclose(oracle[:, 0, -1], grade):
            raise ArithmeticError("Incomplete oracle")
        for control, value in ((0, proposed), (1, oracle)):
            delta = value - target
            if (value < -1e-6).any() or (value > 1 + 1e-6).any():
                raise ArithmeticError("Invalid prediction")
            yield dict(
                method=method,
                oracle=control,
                n=n,
                used=good,
                intervals=num.sum(),
                mae=(np.abs(delta) * weights).sum() if good else np.nan,
                mse=(np.square(delta) * weights).sum() if good else np.nan,
                bias=(delta * weights).sum() if good else np.nan,
                full_mae=np.abs(delta[:, 0, -1]).mean(),
                full_mse=np.square(delta[:, 0, -1]).mean(),
            )
