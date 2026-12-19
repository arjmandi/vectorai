"""Exact rational certificates for the continuous, adversarial continuation problem."""

from itertools import chain

from sympy import QQ, Poly, Rational, symbols

SHARE = symbols("s")


def rational(x):
    """Use integers, rational objects or strings. Avoid silently certifying rounded floats."""
    if isinstance(x, (float, complex)) or getattr(getattr(x, "dtype", None), "kind", "") in (
        "f",
        "c",
    ):
        raise ValueError("Spell out the intended rational input")
    return Rational(x)


def nonnegative(expression):
    """Check signs exactly using square-free factors and open-interval root counts."""
    p = Poly(expression, SHARE, domain=QQ)
    if p.is_zero:
        return True
    if p.eval(0) < 0 or p.eval(1) < 0:
        return False
    # In (0, 1) a real zero has a sign change exactly for odd multiplicity.
    for factor, order in p.sqf_list()[1]:
        if order % 2:
            interior = (
                factor.count_roots(0, 1) - int(factor.eval(0) == 0) - int(factor.eval(1) == 0)
            )
            if interior:
                return False
    for j in range(2, int(p.degree()) + 3):
        value = p.eval(Rational(1, j))
        if value:
            return bool(value > 0)
    raise ArithmeticError("Exceeded the degree bound on distinct roots")


def certifies(original, replacement, ratio, center, radius, tolerance):
    y, z, c = [tuple(rational(x) for x in block) for block in (original, replacement, center)]
    r, bound, error = (rational(x) for x in (ratio, radius, tolerance))
    if (
        r <= 0
        or bound < 0
        or error < 0
        or not len(y) == len(z) == len(c)
        or not y
        or any(not v.is_finite for v in chain(y, z, c, (r, bound, error)))
    ):
        raise ValueError("Check rational inputs")
    a, s = 1 / r - 1, SHARE
    g = error * (1 + a * s) - abs(a) * bound * s * (1 - s)
    length = sum((v - u - a * s * (u - w)) ** 2 for u, v, w in zip(y, z, c, strict=True))
    return nonnegative(g) and nonnegative(g * g - (1 - s) ** 2 * length)


def brackets(original, replacement, ratio, center, radius, digits=6):
    """Consecutive multiples of 10^-digits bracketing the exact worst error."""
    if not isinstance(digits, int) or digits < 0 or digits > 18:
        raise ValueError("Invalid precision")
    scale = 10**digits

    def accepts(n):
        return certifies(original, replacement, ratio, center, radius, Rational(n, scale))

    if accepts(0):
        return 0, 0
    left, right = 0, scale
    while not accepts(right):
        left, right = right, 2 * right
    while right - left > 1:
        m = (left + right) // 2
        if accepts(m):
            right = m
        else:
            left = m
    return left, right
