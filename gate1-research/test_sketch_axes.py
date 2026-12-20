"""One-bit projection geometry independent of the corpus."""

import numpy as np
import pytest
from sketch_axes import distort
from sketch_compare import choose
from sketch_geometry import transform


def test_separated_and_hidden():
    z = np.array([0.125, -2.0])
    for key in ("mixed", "axis"):
        b = transform(2, key)
        s = np.where(b @ z >= 0, 1.0, -1.0)
        proxy, flips, unchanged, metrics = distort(z, b, s)
        assert np.isclose(metrics["sse"], metrics["identity"])
        assert metrics["lower"] <= metrics["sse"]
        if key == "axis":
            assert not flips.any() and not unchanged.any()
        else:
            assert unchanged.tolist() == [True, False] and proxy[0] == 0
        with pytest.raises(ValueError):
            distort(z, b, -s)
        with pytest.raises(ValueError):
            distort(z, b * 0.9, s)


def test_reflection_and_lower_bound():
    rng = np.random.default_rng(349)
    for k in (4, 16, 64, 128):
        b = transform(k, "mixed")
        z = rng.normal(size=k)
        t = b @ z
        s = np.where(t >= 0, 1.0, -1.0)
        _, flip, still, metrics = distort(z, b, s)
        assert np.isclose(metrics["lower"], z[flip] @ z[flip])
        for j in range(k):
            alt = z.copy()
            alt[j] *= -1
            assert bool(still[j]) == np.array_equal(b @ alt >= 0, t >= 0)


def test_selector_only_uses_eligible_losses():
    losses = {"one": 1.0, "two": 1.0, "three": 0.0}
    assert choose(losses, ["two", "one"]) == "two"
    with pytest.raises(ValueError):
        choose(losses, [])
    with pytest.raises(ValueError):
        choose({"two": np.inf}, ["two"])
