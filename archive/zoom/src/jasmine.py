"""Minimax sampling for later queries of a signed collection of attention responses."""

from dataclasses import dataclass

import numpy as np


def require(ok, why="Invalid gate observations"):
    if not ok:
        raise ValueError(why)


def low(a):
    require(np.ndim(a) == 0 and 0 < a < 1)
    return 0.5 * np.log(a)


def coord(a, t):
    """Ordinary odds to the logarithm of the square-root coordinate."""
    low(a)
    t = np.asarray(t, dtype="f8")
    require((t >= 0).all())
    with np.errstate(divide="ignore"):
        return 0.5 * np.where(
            t <= 1,
            np.log((np.minimum(t, 1) + a) / (1 + np.minimum(t, 1))),
            np.log1p((a - 1) / (1 + t)),
        )


def odds(a, y):
    lo = low(a)
    y = np.asarray(y, dtype="f8")
    require(np.all((y >= lo) & (y <= 0)))
    with np.errstate(divide="ignore"):
        return np.where(y == 0, np.inf, a * np.expm1(2 * (y - lo)) / (-np.expm1(2 * y)))


def weight(a, y):
    return (-np.expm1(2 * (low(a) - y))) * (-np.expm1(2 * y)) / (2 * (1 - a))


def product(y, z):
    return np.tanh(0.5 * (np.asarray(z) - np.asarray(y)[..., None]))


def risk(a, y, z):
    """Unit total variation, exact risk in real arithmetic."""
    return weight(a, np.asarray(y)) * np.abs(np.prod(product(y, z), axis=-1))


def slope(a, y, z):
    return (
        2 / np.expm1(2 * (y - low(a)))
        - 2 / np.expm1(-2 * y)
        + (1 / np.sinh(y[..., None] - z)).sum(-1)
    )


def extremes(a, z, polynomial=False):
    """One log-coordinate maximum per interval. Numerical proposal only."""
    z = np.asarray(z, dtype="f8")
    lo = low(a)
    if polynomial:
        require(z.ndim == 1 and np.all(z == 0))
        left, right = np.array([lo]), np.array([0.0])
    else:
        require(z.ndim == 1 and np.all(np.diff(np.r_[lo, z, 0]) > 0))
        left, right = np.r_[lo, z], np.r_[z, 0.0]
    for _ in range(52):
        y = 0.5 * (left + right)
        with np.errstate(divide="ignore"):
            up = slope(a, y, z) > 0
        left, right = np.where(up, y, left), np.where(up, right, y)
    y = 0.5 * (left + right)
    return y, risk(a, y, z)


def initial(a, r, method):
    require(isinstance(r, (int, np.integer)) and r >= 0)
    x = np.arange(1, r + 1, dtype=float) / (r + 1)
    mid = (np.arange(r, dtype=float) + 0.5) / max(1, r)
    begin = low(a)
    if method == "visibility":
        return coord(a, x / (1 - x))
    if method == "odds":
        return coord(a, np.exp(2 * begin * (1 - mid)))
    if method == "log":
        return begin * (1 - mid)
    if method == "power":
        return np.zeros(r)
    if method == "chebyshev":
        return 0.5 * begin * (1 + np.cos(np.pi * x))
    raise ValueError("Unknown sampling rule")


def optimal(a, r, limit=60):
    """Equalize the log peaks. The derivative in the position of each peak vanishes."""
    lo = low(a)
    z = initial(a, r, "chebyshev")
    y, f = extremes(a, z)
    if r < 2:
        return z, 0
    for step in range(limit):
        v = np.log(f)
        gap = np.ptp(v)
        if gap < 5e-12:
            return z, step
        jac = -1 / np.sinh(y[:, None] - z[None, :])
        inc = np.linalg.solve(np.diff(jac, axis=0), -np.diff(v))
        for j in range(36):
            u = z + inc * (0.5**j)
            u = 0.5 * (u + lo - u[::-1])
            if np.min(np.diff(np.r_[lo, u, 0.0])) <= 0:
                continue
            at, h = extremes(a, u)
            if np.ptp(np.log(h)) < gap:
                z, y, f = u, at, h
                break
        else:
            require(gap < 5e-9, "Peak update stopped")
            return z, step
    raise ArithmeticError("Unresolved peak spread")


def observations(x, t):
    """Rows are settings. Columns are possible sources."""
    x, t = np.asarray(x, float), np.asarray(t, float)
    require(
        x.ndim == 1 and t.ndim == 1 and (t >= 0).all() and (x > 0).all() and np.isfinite(x).all()
    )
    return x / (x + t[:, None])


@dataclass
class Decoder:
    a: float
    s: np.ndarray

    def __post_init__(self):
        self.s = np.asarray(self.s, float)
        require(
            0 < self.a < 1
            and self.s.ndim == 1
            and np.min(np.diff(np.r_[np.sqrt(self.a), self.s, 1.0])) > 0
        )
        self.r = len(self.s)
        self.y = np.log(self.s)
        self.gates = odds(self.a, self.y)
        self.h = weight(self.a, self.y)
        self.anchor = self.a / (self.a + self.gates)
        p = product(self.y, self.y)
        np.fill_diagonal(p, 1.0)
        self.scale = np.prod(p, axis=1) * self.h
        require(np.all(np.isfinite(self.scale) & (self.scale != 0)))

    def coeff(self, t):
        """One optimal decoder for every query. Never divide by the distance to a sample."""
        t = np.asarray(t, float)
        require(t.ndim == 1 and np.all(t >= 0))
        y = coord(self.a, t)
        z = product(y, self.y)
        h = weight(self.a, y)
        if not self.r:
            return (self.a / (self.a + t) + h)[:, None]
        before = np.cumprod(np.column_stack([np.ones(len(t)), z]), axis=1)
        after = np.cumprod(np.column_stack([np.ones(len(t)), z[:, ::-1]]), axis=1)
        g = h[:, None] * before[:, :-1] * after[:, -2::-1] / self.scale
        w0 = self.a / (self.a + t) + h * before[:, -1] - g @ self.anchor
        out = np.column_stack([w0, g])
        i, j = np.where(t[:, None] == self.gates)
        out[i] = 0
        out[i, j + 1] = 1.0
        return out

    def bound(self, t):
        return risk(self.a, coord(self.a, t), self.y)

    def store(self, x, b):
        x = np.asarray(x, float)
        b = np.asarray(b, float)
        require(np.all((self.a <= x) & (x <= 1)) and x.shape == b.shape and np.isfinite(b).all())
        return observations(x, np.r_[0.0, self.gates]) @ b


def witness(model, t):
    """Alternating signed pair as a diagnostic in double precision."""
    a = model.a
    require(0 < t < np.inf and not np.any(model.gates == t))
    q = (1 - np.exp(coord(a, np.r_[model.gates, t]))) / (
        1 + np.exp(coord(a, np.r_[model.gates, t]))
    )
    target = np.pi * np.arange(model.r + 2)
    lo = np.zeros(len(target))
    hi = np.full_like(lo, np.pi)
    for _ in range(56):
        middle = 0.5 * (lo + hi)
        theta = middle[:, None] / 2
        phase = (2 * np.arctan2((1 + q) * np.sin(theta), (1 - q) * np.cos(theta))).sum(1)
        up = phase < target
        lo, hi = np.where(up, middle, lo), np.where(up, hi, middle)
    x = a + (1 - a) * np.sin(0.25 * (lo + hi)) ** 2
    x[0] = a
    x[-1] = 1.0
    dist = np.abs(x[:, None] - x)
    np.fill_diagonal(dist, 1.0)
    log = np.log(x[:, None] + model.gates).sum(1) - np.log(dist).sum(1)
    size = np.exp(log - np.max(log))
    b = size / size.sum()
    b[1::2] *= -1
    return x, b
