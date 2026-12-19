import numpy as np
import pytest
from scipy.special import softmax

from src.native import extension


def independent(a, b):
    pairs = np.array(
        [(i, j) for i in range(len(a)) for j in range(i + 1, min(i + 30, len(a)) + 1)], "i"
    )
    x, y = pairs.T
    sizes = y - x
    f = np.array([v[x, 0] + v[y - 1, 1] for v in (a, b, (a + b) * 0.5)])
    mass = softmax(f, axis=1)
    overlap = (
        2
        * np.maximum(np.minimum(y[:, None], y) - np.maximum(x[:, None], x), 0)
        / (sizes[:, None] + sizes)
    )
    value = mass @ overlap
    regret = value[:2].max(1, keepdims=True) - value[:2]
    choices = np.vstack([mass, value, value[:2].mean(0), value[:2].min(0), -regret.max(0)])
    return pairs, mass, value, choices


def test_extrema():
    rng = np.random.default_rng(4137)
    for n in (1, 2, 7, 17, 31, 42):
        for scale in (0.0, 0.04, 2.0, 47.0):
            a = rng.normal(size=(n, 2)) * scale
            b = rng.normal(size=(n, 2)) * scale
            spans, p, u, choices = independent(a, b)
            rows = extension("mango").decode(a, b, [0, n], [[0, 1]])[0]
            for j, (s, t, *values) in enumerate(rows):
                (i,) = np.flatnonzero((spans == (s, t)).all(1))
                assert np.allclose(values, np.r_[p[:, i], u[:, i]], rtol=0, atol=2e-12)
                if j < 9:
                    assert abs(choices[j].max() - choices[j, i]) < 2e-12
            for z in np.linspace(0, 1, 7):
                mix = z * u[0] + (1 - z) * u[1]
                worst = rows[7]
                guarantee = min(worst[5:7])
                assert z * worst[5] + (1 - z) * worst[6] + 1e-12 >= guarantee
                selected = rows[8]
                regret = max(u[0].max() - selected[5], u[1].max() - selected[6])
                assert mix.max() - (z * selected[5] + (1 - z) * selected[6]) <= regret + 2e-12


def test_extra_out_of_domain_and_no_row_contamination():
    x = np.arange(22).reshape(-1, 2)
    a = extension("mango").decode(x, -x, [0, 3, 11], [[0, 4], [8, 10]])
    assert np.array_equal(
        a[1, :9], extension("mango").decode(x[3:], -x[3:], [0, 8], [[0, 1]])[0, :9]
    )
    assert (a[:, 9, 2:5] == 0).all() and (a[1, 9, 5:] == 0).all()
    assert (a[0, 9, 5:] > 0).all()
    with pytest.raises(ValueError):
        extension("mango").decode(x, -x, [0, 13, 11], [[0, 1], [0, 1]])
