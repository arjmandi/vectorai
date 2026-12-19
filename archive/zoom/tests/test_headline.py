from itertools import combinations

import numpy as np
import pytest

from src.headline import Evidence, clip, fold, forecast, learned


@pytest.mark.parametrize("seed", range(47))
def test_retention(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(1, 11)
    value = rng.integers(-9, 8, n)
    for count in range(n + 1):
        chosen = fold(value, count)
        assert chosen.sum() == count
        assert value[chosen].sum() == max(
            value[list(s)].sum() for s in combinations(range(n), count)
        )


@pytest.mark.parametrize("seed", range(29))
def test_nested(seed):
    rng = np.random.default_rng(seed)
    n = 2 + rng.integers(1, 12)
    lengths = rng.integers(6, 37, n)
    words = rng.choice(
        ["Jo", "did", "not", "choose", "any", "red", "flowers", "today.", "allegedly"],
        size=lengths.sum(),
    ).tolist()
    h = Evidence.from_text(
        " ".join(words), lengths, "Jo allegedly did not choose red flowers. " * 12
    )
    assert len(h.title.split()) == 48
    u = rng.random(len(words))
    g = rng.random(len(words) - 1)
    a = h.pick(u, g, 90, condition=rng.uniform(-1, 1))
    b = h.pick(u, g, 90, keep=False, required=a)
    assert len(h.render(a, True).split()) <= 144
    assert h.render(a, True).startswith(h.title)
    assert set(a) <= set(b)
    assert len(b) <= 144
    assert h.scope.omitted(a) == h.scope.omitted(b) == 0
    assert len(h.excerpts(b)) <= 6
    for p, q, t in h.excerpts(b):
        assert q - p >= 3 and t == " ".join(words[p:q])
    assert np.isfinite(h.describe(a, b, u, g)).all()


def test_zero_notice():
    x = np.arange(50).reshape(10, 5)
    fit = learned(x, np.ones(10))
    np.testing.assert_array_equal(forecast(x, fit), np.ones(10))
    assert clip("word", 0) == ""
    for count in (-1, 3, 0.1):
        with pytest.raises(ValueError):
            fold([1.0, 2.0], count)
    with pytest.raises(ValueError):
        Evidence.from_text("One word", [8], "Title")
    h = Evidence.from_text("One complete sentence.", [3], "Separate statement.")
    for ids in ((-1,), (1, 1), (2, 1), (0, 3)):
        with pytest.raises(ValueError):
            h.excerpts(ids)
