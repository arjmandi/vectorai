import numpy as np
import pytest

from src.carriers import sample


@pytest.mark.parametrize("types", [1, 7, 8, 9, 23, 204, 30522])
def test_intervention(types):
    source = np.arange(4096) % types
    rows = list(sample(source, types, passes=3))
    repeated = list(sample(source, types, passes=3))
    assert len(rows) == 3
    for (x, a, b, t), ref in zip(rows, repeated, strict=True):
        assert len(x) == (types + 7) // 8
        np.testing.assert_array_equal(np.sort(t), np.arange(types))
        np.testing.assert_array_equal(x[a, b], t)
        np.testing.assert_array_equal(a * 8 + b // 8, np.arange(types))
        for one, two in zip((x, a, b, t), ref, strict=True):
            np.testing.assert_array_equal(one, two)


def test_tail():
    text = np.zeros(64, dtype=np.uint16)
    for x, a, b, t in sample(text, 9):
        np.testing.assert_array_equal(x[a, b], t)
        assert not x[-1, 8:].any()
    with pytest.raises(ValueError):
        list(sample(text[:20], 8))
