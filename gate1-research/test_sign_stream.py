import numpy as np
import pytest
from angular_planes import acquire
from sign_stream import TOTAL, WEIGHT, confidence, initialize, mixture, route, update


@pytest.mark.parametrize(
    "shift,divisor,profile",
    [(0, 1, "active"), (384, 8, "broad"), (768, 128, "active"), (768, 0, "broad")],
)
def test_route(shift, divisor, profile):
    rng = np.random.default_rng(515)
    n = 21
    shape = (n, 9)
    q = dict(
        hist=rng.integers(0, 100, size=shape),
        valid=rng.random(shape) > 0.3,
        expected=rng.normal(size=(*shape, 48)).astype("f4"),
    )
    q["valid"][:, 0] = True
    bits = rng.integers(0, 2, size=133)
    s, c, _ = acquire(q, 1, 12, len(bits), profile, shift, divisor=divisor, bits=bits)
    signs = np.zeros_like(s)
    offsets = np.zeros_like(c)

    def visit(j, i, a, b):
        values = bits[j : j + len(i)]
        signs[i, a] = 2 * values - 1
        offsets[i, a] = b
        return values

    assert route(q, 12, len(bits), profile, shift, divisor, visit) == len(bits)
    np.testing.assert_array_equal(signs, s)
    np.testing.assert_array_equal(offsets, c)


def test_update():
    q = np.asarray([[0.0, 1.0, 0.0], [0.25, 0.25, 0.5]])
    valid = np.asarray([[True, True, False], [True, True, True]])
    u = initialize(q, valid)
    c = confidence()
    assert c[8192] == TOTAL // 2
    assert mixture(u[1], np.asarray([1, TOTAL - 1, TOTAL // 2])) == TOTAL // 2
    a = update(u[0], np.asarray([TOTAL - 1, 1, 1]), 1)
    assert a[2] == 0 and max(a) <= WEIGHT and min(a[:2]) >= 1
