from dataclasses import dataclass

import numpy as np
import pytest

from src.tulip_model import LEVELS, METHODS, Schedule, intervals, region, regional_example
from src.tulip_signal import wave


@dataclass
class Table:
    x: np.ndarray
    names: tuple
    spans: np.ndarray | None = None
    sizes: np.ndarray | None = None
    groups: np.ndarray | None = None


def examples():
    index = []
    for i, base in enumerate((50, 500)):
        for t in (0, 8, 13, 16, 24, 32, 39):
            k = 0 if t in (0, 39) else 2 if t in (8, 24) else 1
            index.append((0, i, i, base, base + 39, t + base, k))
    index = np.asarray(index)
    scores = np.random.default_rng(81554).normal(size=(len(index), 28, 2)).astype("f")
    return Schedule(index, np.array([0, 7, 14]), scores)


@pytest.mark.parametrize("method", METHODS)
def test_unpaid_values_and_regions_are_invisible(method):
    d = examples()
    slot = np.array([[0, 1, -1]])
    raw = Table(np.zeros((1, 3, 1)), ("test",))
    spans = np.array([[40, 55], [53, 57], [49, 93], [60, 85], [501, 518], [510, 527], [1001, 1003]])
    clauses = Table(
        np.zeros((7, 1)), ("test",), spans, np.array([4, 2, 1]), np.array([0, 0, 0, 0, 1, 1, 2])
    )

    def inputs():
        c = d.expose(LEVELS[method])
        x = regional_example(raw, slot, c, method)
        parts = intervals(clauses, np.zeros(3, "i"), np.arange(3), slot, c, method)
        assert np.isfinite(x.x).all() and np.isfinite(parts.x).all()
        assert not x.x[0, 2].any() and not parts.x[-1].any()
        assert np.array_equal(x.x, regional_example(raw, slot, c, region(method)).x)
        return x.x, parts.x

    first = inputs()
    d.values[d.items[:, 6] > LEVELS[method]] = np.nan
    second = inputs()
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a, b)


def test_matching_signal_is_identifiable_in_the_middle():
    d = examples()
    d.values.fill(0)
    d.values[:7, :, 0] = wave(d.items[:7, 5], 57, 81, "integral")[:, None]
    c = d.expose(2)
    span = np.array([[57, 81], [52, 55], [74, 79]])
    clauses = Table(np.zeros((3, 1)), ("bias",), span, np.array([3]), np.zeros(3, "i"))
    profiles = intervals(clauses, np.array([0]), np.array([0]), np.zeros((1, 1), "i"), c, "pulse8")
    a = profiles.x[:, profiles.names.index("prefix_integral_level_agreement_last")]
    assert a[0] == pytest.approx(1.0)
    assert a[0] > a[1] and a[0] > a[2]
