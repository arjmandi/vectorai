"""Retained initialization and invalidity checks."""

import math

import numpy as np
import pytest
from cavity_wire import MODES
from relation_law import DEPTH
from string_wire import decode_choice, flat, remove, retained


def test_affine_rk4():
    # Integrate a constant target. The removed mass should leave the target.
    start = np.array([[0.9, 0.1], [0.05, 0.95]])
    target = np.array([[0.3, 0.7], [0.7, 0.3]])
    h = DEPTH / MODES["field"]
    q = start.copy()
    for _ in range(MODES["field"]):
        a = target - q
        b = target - (q + h * a / 2)
        c = target - (q + h * b / 2)
        d = target - (q + h * c)
        q += h * (a + 2 * b + 2 * c + d) / 6
    m = retained("field")
    np.testing.assert_allclose(remove(q, start, m), target, atol=1.0e-12)
    assert m > math.exp(-DEPTH)


def test_second_order():
    for method in ("phase", "time", "long", "frozen"):
        assert retained(method) == math.exp(-DEPTH)
    for method in ("prior", "stack", "single", "exact"):
        assert retained(method) == 0
    with pytest.raises(ValueError):
        retained("adhoc")


def test_error():
    x = np.array([[1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError):
        remove(x, x[::-1], 0.2)
    with pytest.raises(ValueError):
        remove(x, x, 1.0)
    with pytest.raises(ValueError):
        flat(b"abc")
    with pytest.raises(ValueError):
        flat(bytes(1024))


def test_endpoint_counterexample():
    initial = np.array([[0.01, 0.99]])
    terminal = np.array([[0.507, 0.493]])
    q = initial * retained("field") + terminal * (1 - retained("field"))
    groups = np.array([[4, 5]])
    x, _ = decode_choice(q, initial, groups, None, "field", "raw")
    y, _ = decode_choice(q, initial, groups, None, "field", "average")
    assert (x[0], y[0]) == (5, 4)
