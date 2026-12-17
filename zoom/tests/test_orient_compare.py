import numpy as np
import pytest

from src.native import extension
from src.orient import DIM, Source, nodes, normalize, weights
from src.orient_compare import MODELS, audit, design, raw_scores


def test_series_evaluation():
    x = np.r_[np.linspace(-6, 6, 8001), 0.01, 0.0001, 0.3, 1e-10, 1e-25]
    observed = extension("orient").coeff(x)
    expected = weights(x / 3 + 2, 3, 24)[0]
    np.testing.assert_allclose(observed, expected, rtol=0, atol=4e-15)
    with pytest.raises(ValueError):
        extension("orient").coeff(np.array([6.1]))


@pytest.mark.parametrize("seed", range(3))
def test_comparison(seed):
    rng = np.random.default_rng(seed)
    chapters = []
    for n in (1, 9, 38, 151, 257):
        a = rng.uniform(-3, 3, n)
        if seed == 1:
            a *= 0
        if seed == 2:
            a = np.sign(a) * 3
        chapters.append(
            Source(normalize(0.25 + rng.normal(size=(n, DIM))), rng.integers(1, 50, n), a)
        )
    chapters.append(chapters[2])
    t = np.r_[0.0, 4.0, nodes(8), nodes(7), np.linspace(0, 4, 36)]
    z = normalize(rng.normal(size=(len(t), DIM)))
    z[::3] = chapters[-1].full(t[::3])
    truth = raw_scores(chapters, t, z)
    for k in MODELS:
        table = np.stack([design(c, k) for c in chapters])
        check = audit(table, t, z, truth, k)
        assert not check["false"].any() and not check["certified"][::3].any()
        assert check["noise"].max() < 1e-9 and check["excess"].max() < 1e-12
        if k == "adaptive":
            assert (check["bill"] <= len(chapters) * 6).all()
        elif k == "raw8":
            assert check["worst"][2:10].max() < 1e-8
        elif k == "unit8":
            assert check["worst"][2:10].max() < 1e-12
            assert not check["certified"].any()
