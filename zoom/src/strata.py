"""Sharp cardinality bounds with a one-pass, finite-path reconstruction."""

from dataclasses import dataclass
from fractions import Fraction as F

from .native import extension
from .strand import minimum, power, root, unseen

BITS = 96
P = 1 << BITS


def ensure(ok):
    if not ok:
        raise ArithmeticError("Unresolved path certificate")


def term(n, mode, j, i, bits):
    d = abs(i - j)
    p = (d, i + j + 1, 2 * n - i - j - 1, 2 * n - d)
    x = [power(mode, h, bits) for h in p]
    return sum(v[0] for v in x), sum(v[1] for v in x)


def compare(n, mode, j, i, k):
    """Sign of the exact Green weight at i minus the weight at k."""
    ensure(0 <= j < n and 0 <= i < n and 0 <= k < n)
    if i == k:
        return 0
    if i > k:
        return -compare(n, mode, j, k, i)
    if i >= j:
        return 1
    if k <= j:
        return -1
    if j - i == k - j:
        return int(2 * j < n - 1) - int(2 * j > n - 1)
    for bits in (144, 256, 512):
        a, b = term(n, mode, j, i, bits)
        c, d = term(n, mode, j, k, bits)
        if a > d:
            return 1
        if b < c:
            return -1
    raise ArithmeticError("Cannot compare endpoints")


def best(n, mode, j, k):
    """Exchange adjacent windows by the sign of the outgoing minus incoming weight."""
    ensure(1 <= k <= n and 0 <= j < n)
    low = max(0, j - k + 1)
    high = min(j, n - k)
    while low < high:
        pivot = (low + high) // 2
        if compare(n, mode, j, pivot, pivot + k) < 0:
            low = pivot + 1
        else:
            high = pivot
    a, b = low, low + k - 1
    ensure(0 <= a <= j <= b < n)
    ensure(
        (not a or compare(n, mode, j, b, a - 1) >= 0)
        and (b == n - 1 or compare(n, mode, j, a, b + 1) >= 0)
    )
    return a, b


def test_window(n, mode, j, k, eps):
    if k == 0:
        return False, (j, j - 1), F(1), F(1)
    a, b = best(n, mode, j, k)
    for bits in (144, 256, 512):
        l0, h = unseen(n, mode, j, a, b, bits)
        if h <= eps or l0 > eps:
            return h <= eps, (a, b), l0, h
    raise ArithmeticError("Cannot certify window threshold")


@dataclass(frozen=True)
class Plan:
    n: int
    mode: int
    j: int
    eps: F
    left: int
    right: int
    fail_left: int
    fail_right: int
    upper: F
    lower: F

    @property
    def count(self):
        return self.right + 1 - self.left

    def audit(self):
        c = test_window(self.n, self.mode, self.j, self.count, self.eps)
        d = test_window(self.n, self.mode, self.j, self.count - 1, self.eps)
        ensure(
            c[0]
            and not d[0]
            and c[1] == (self.left, self.right)
            and d[1] == (self.fail_left, self.fail_right)
        )
        ensure(c[-1] == self.upper <= self.eps < self.lower == d[-2])
        return self


def plan(n, mode, j, eps):
    n, j, eps = int(n), int(j), F(eps)
    ensure(0 <= j < n and mode in (2, 3) and 0 < eps < 1)
    r = minimum(n, mode, j, eps)
    upper = 1 + min(r, j) + min(r, n - j - 1)
    low = 0
    # In a long interior, a symmetric window and the optimum often differ by zero or one.
    for smaller in (upper - 1, upper - 2):
        if smaller <= 0 or not test_window(n, mode, j, smaller, eps)[0]:
            low = max(0, smaller)
            break
        upper = smaller
    while low + 1 < upper:
        k = (low + upper) // 2
        if test_window(n, mode, j, k, eps)[0]:
            upper = k
        else:
            low = k
    _, (a, b), _, high = test_window(n, mode, j, upper, eps)
    _, (c, d), fail, _ = test_window(n, mode, j, low, eps)
    return Plan(n, mode, j, eps, a, b, c, d, high, fail).audit()


def pair(x):
    return int(x[0]) * (1 << 64) + int(x[1])


def pow_ratio(mode, k):
    a, b = power(mode, k, 192)
    return F(a, 1 << 192), F(b, 1 << 192)


def error_terms(r, values, n, mirror):
    if not n:
        return (F(0), F(0)), (F(0), F(0))
    scale = F(1, 1 - r)
    step = F(1, P)
    x = F(pair(values[:2]), P)
    y = F(pair(values[2:]), P)
    forward = (x, x + scale * step * (1 + 2 * scale))
    reverse = (y, y + n * step * (1 + 4 * scale)) if mirror else (F(0), 2 * scale)
    return forward, reverse


def read_window(p):
    """A rigorous interval for the actual demonstration, using just the optimal window."""
    n, m, j, u, v = p.n, p.mode, p.j, p.left, p.right
    a, b = root(m, BITS)
    d0 = pow_ratio(m, 2 * n - 1 - 2 * j)
    d1 = pow_ratio(m, 2 * j + 1)
    h0 = pow_ratio(m, j + 1 + u)
    h1 = pow_ratio(m, 2 * n - 1 - j - v)
    # Omit negligible reflected terms only when also covering them by their full range.
    use0 = h0[1] > F(1, P)
    use1 = h1[1] > F(1, P)
    x, y = extension("strata").window(n, j, u, v, *divmod(a, 1 << 64), use0, use1)
    r = F(b, P)
    f0, g0 = error_terms(r, x, j - u + 1, use0)
    f1, g1 = error_terms(r, y, v - j, use1)
    s = pow_ratio(m, 1)
    full = pow_ratio(m, 2 * n)
    values = []
    for i in (0, 1):
        left = (1 + d0[i]) * (f0[i] + h0[i] * g0[i])
        right = (1 + d1[i]) * (s[i] * f1[i] + h1[i] * g1[i])
        base = (1 - s[1 - i]) / (1 + s[1 - i]) / (1 - full[i])
        values.append((left + right) * base)
    lo = max(F(-1), values[0] - 1)
    hi = min(F(1), values[1] - 1 + 2 * p.upper)
    ensure(lo <= hi)
    return lo, hi
