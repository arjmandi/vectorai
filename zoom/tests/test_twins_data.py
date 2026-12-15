import numpy as np
import pytest

from src.twins_data import CLS, MASK, SEP, N, V, prompted, substitutions, validate_codes


def test_prompted():
    a = prompted([[CLS, 232, SEP], [CLS, MASK, 2549, SEP]])
    assert a.shape == (2, 32)
    assert a[0, :5].tolist() == [CLS, 1, 232, SEP, MASK]
    assert validate_codes(a, False).sum(1).tolist() == [4, 5]


@pytest.mark.parametrize(
    "bad", [[CLS, 42], [CLS] * N + [SEP], [CLS, -1, SEP], [CLS, V, SEP], [SEP]]
)
def test_prompt_guard(bad):
    with pytest.raises(ValueError):
        prompted([bad])


def test_cover():
    a = prompted([[CLS] + [1111] * 12 + [SEP], [CLS] + [1999] * 9 + [SEP]])
    x = substitutions(np.random.default_rng(42), a, 4000, 8)
    np.testing.assert_array_equal(x, substitutions(np.random.default_rng(42), a, 4000, 8))
    assert np.bincount(x.ravel())[999:].min() > 0 and x.max() == V - 1
    assert set(validate_codes(x, False).sum(1)) == {12, 15}
    with pytest.raises(ValueError):
        substitutions(np.random.default_rng(42), a, 4000, 11)


def test_mask():
    a = prompted([[CLS, SEP]])
    for i, x in [(0, 1), (1, 2), (2, MASK), (4, 123), (4, V)]:
        b = a.copy()
        b[0, i] = x
        with pytest.raises(ValueError):
            validate_codes(b, False)
    with pytest.raises(ValueError):
        validate_codes(a, True)
