"""Nonlinear gradient dynamics for a nested hierarchy with safe level boundaries."""

import numpy as np

HALF = np.log(2.0)


def speed(rho, y):
    """Time is measured in units of one coefficient. y = -log(1-z)."""
    return 1.0 + rho * np.tanh(3.0 * np.exp(-y)) ** 2


def physical(z, rho, rate=1.0):
    return rate * (1 - z) * (1 + rho * np.tanh(3 * (1 - z)) ** 2)


def tiers(paths, count):
    levels = np.full(count, len(paths), np.int16)
    last = set()
    for j, path in enumerate(paths):
        s = set(path)
        if not last <= s or len(s) != len(path) or not all(0 <= i < count for i in path):
            raise ValueError("Paths must be nested sets of valid source addresses.")
        levels[list(s - last)] = j
        last = s
    return levels


def rate(levels):
    return np.log(4.0) * 8.0 ** (-np.asarray(levels, dtype="d"))


def reference(rho, order=32):
    """Gauss-Legendre reference to the hitting time, never used to fit the operator."""
    a, w = np.polynomial.legendre.leggauss(order)
    s = np.asarray(rho, dtype="d")
    return sum(
        (HALF / 2.0) * c / speed(s, HALF * (v + 1.0) / 2.0) for v, c in zip(a, w, strict=True)
    )


def network(rho, y, params):
    """Predict all speed samples from the equation parameters and log-residual coordinates."""
    a, b = np.broadcast_arrays(np.asarray(rho, "d"), np.asarray(y, "d"))
    x = np.stack([a * 2 - 1, b * (2.0 / HALF) - 1], -1)
    for k in range(3):
        x = x @ params[f"w{k}"] + params[f"b{k}"]
        if k < 2:
            x = np.tanh(x)
    return 1 + np.clip(x[..., 0], 0.0, 1.0)


def uniform(rho, intervals=8, model=None):
    """Use a trapezoid sum for a generated or explicit field."""
    if intervals < 1:
        raise ValueError(intervals)
    s = np.asarray(rho, dtype="d")
    y = np.linspace(0, HALF, num=intervals + 1)
    ret = np.empty_like(s)
    for j in range(0, s.size, 1024):
        shape = s.ravel()[j : j + 1024, None]
        v = speed(shape, y) if model is None else network(shape, y, model)
        ret.ravel()[j : j + 1024] = np.trapezoid(1 / v, x=y, axis=1)
    return ret


def certified(rho, time, max_steps=14):
    """Decide threshold events from monotone integrand bounds. Return 0 when undecided.

    +1 means reached. -1 means unreached. Refinement reuses the previous end points.
    A floating-point safety allowance is used. Proof applies to exact arithmetic.
    """
    s, t = np.broadcast_arrays(np.asarray(rho, "d"), np.asarray(time, "d"))
    if np.any((s < 0) | (s > 1) | (t < 0)) or not np.isfinite(s + t).all():
        raise ValueError("Invalid rates")
    status = np.zeros(s.size, "i1")
    work = np.zeros(s.size, "i4")
    r = s.ravel()
    t = t.ravel()
    eps = 5e-12
    status[t >= HALF + eps] = 1
    status[t < HALF / 2 - eps] = -1
    active = np.flatnonzero(status == 0)
    if not len(active):
        return status.reshape(s.shape), work.reshape(s.shape)
    f0 = 1 / speed(r[active], 0.0)
    f1 = 1 / speed(r[active], HALF)
    estimate = (f0 + f1) * HALF / 2
    radius = (f1 - f0) * HALF / 2
    work[active] = 2
    for j in range(max_steps + 1):
        inside = t[active] >= estimate + radius + eps
        outside = t[active] < estimate - radius - eps
        status[active[inside]] = 1
        status[active[outside]] = -1
        left = ~(inside | outside)
        if not left.any() or j == max_steps:
            break
        active = active[left]
        radius = radius[left] / 2
        n = 2**j
        ys = (np.arange(n) + 0.5) * (HALF / n)
        ref = np.empty(len(active))
        for lo in range(0, len(active), 512):
            use = active[lo : lo + 512]
            ref[lo : lo + 512] = np.mean(1 / speed(r[use, None], ys), axis=1)
        estimate = 0.5 * (estimate[left] + HALF * ref)
        work[active] += n
    return status.reshape(s.shape), work.reshape(s.shape)


def read_at_time(levels, rho, t, mode="bounds", model=None, resolution=8):
    times = np.asarray(t) * rate(levels)
    if mode == "bounds":
        return certified(rho, times)[0]
    if mode == "reference":
        threshold = reference(rho)
    elif mode == "sampled":
        threshold = uniform(rho, resolution, model)
    else:
        raise ValueError(mode)
    return np.where(times >= threshold, 1, -1)


def convex_events(rho, time, max_steps=12):
    """Composite midpoint and trapezoid bracket for convex reciprocal speed."""
    s, t = np.broadcast_arrays(np.asarray(rho, "d"), np.asarray(time, "d"))
    if np.any((s < 0) | (s > 1) | (t < 0)) or not np.isfinite(s + t).all():
        raise ValueError("Invalid rates")
    status = np.zeros(s.size, "i1")
    work = np.zeros(s.size, "i4")
    r = s.ravel()
    t = t.ravel()
    eps = 5e-12
    status[t >= HALF + eps] = 1
    status[t < HALF / 2 - eps] = -1
    active = np.flatnonzero(status == 0)
    upper = (1 / speed(r[active], 0.0) + 1 / speed(r[active], HALF)) * HALF / 2
    work[active] = 2
    for j in range(max_steps + 1):
        if not len(active):
            break
        n = 2**j
        ys = (np.arange(n) + 0.5) * (HALF / n)
        lower = np.empty(len(active))
        for lo in range(0, len(active), 512):
            use = active[lo : lo + 512]
            lower[lo : lo + 512] = HALF * np.mean(1 / speed(r[use, None], ys), axis=1)
        work[active] += n
        upper = (upper + lower) * 0.5
        inside = t[active] >= upper + eps
        outside = t[active] < lower - eps
        status[active[inside]] = 1
        status[active[outside]] = -1
        left = ~(inside | outside)
        active = active[left]
        upper = upper[left]
    return status.reshape(s.shape), work.reshape(s.shape)


def moment_bounds(terms=12, intervals=65536):
    """Document-independent midpoint and trapezoid bounds on nonnegative speed moments."""
    if terms < 1 or intervals < 1:
        raise ValueError("positive counts required")
    h = HALF / intervals

    def u(y):
        return 1 / np.cosh(3 * np.exp(-y)) ** 2

    mids = u((np.arange(intervals) + 0.5) * h)
    ends = u(np.arange(intervals + 1) * h)
    lo = [HALF]
    hi = [HALF]
    for i in range(1, terms + 1):
        lo.append(np.sum(mids**i) * h)
        hi.append(np.trapezoid(ends**i, dx=h))
    return np.array([lo, hi])


def moment_events(rho, time, coeffs):
    """An interval decision using a positive series. Only unresolved coordinates continue."""
    s, t = np.broadcast_arrays(np.asarray(rho, "d"), np.asarray(time, "d"))
    if np.any((s < 0) | (s > 1) | (t < 0)) or not np.isfinite(s + t).all():
        raise ValueError("Invalid rates")
    status = np.zeros(s.size, "i1")
    work = np.zeros(s.size, "i4")
    r = s.ravel()
    t = t.ravel()
    eps = 5e-12
    status[t >= HALF + eps] = 1
    status[t < HALF / 2 - eps] = -1
    active = np.flatnonzero(status == 0)
    v = r[active] / (1 + r[active])
    weight = 1 / (1 + r[active])
    low = np.zeros_like(v)
    high = np.zeros_like(v)
    x = 1 / np.cosh(1.5) ** 2
    for j in range(coeffs.shape[1] - 1):
        if not len(active):
            break
        low += weight * coeffs[0, j]
        high += weight * coeffs[1, j]
        weight = weight * v
        work[active] += 1
        lower = low + weight * coeffs[0, j + 1]
        upper = high + weight * coeffs[1, j + 1] / (1 - v * x)
        inside = t[active] >= upper + eps
        outside = t[active] < lower - eps
        status[active[inside]] = 1
        status[active[outside]] = -1
        left = ~(inside | outside)
        low, high, weight, v, active = low[left], high[left], weight[left], v[left], active[left]
    return status.reshape(s.shape), work.reshape(s.shape)
