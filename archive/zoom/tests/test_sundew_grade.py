import numpy as np

from src.sundew_grade import packages


def test_all_conditions_must_pass_on_the_same_draw():
    ref = np.full((5, 4), 0.8)
    y = ref.copy()
    y[1, 3] -= 0.02
    y[4, 3] -= 0.01
    rates, tests = packages(
        ref,
        y,
        np.full(5, 0.75),
        np.array([0.78, 0.78, 0.78, 0.8, 0.79]),
        np.array([1.51, 1.51, 1.499, 1.5, 1.5]),
        np.array([0.014, 0.014, 0.009, 0.01, 0.01]),
        0.01,
    )
    assert tests["joint"].tolist() == [True, False, False, False, True]
    assert tests["cheap"].tolist() == [True, True, False, True, True]
    assert tests["quality"].tolist() == [True, False, True, True, True]
    np.testing.assert_allclose(rates["room"], [1.4, -0.6, 0.9, 1, 0], atol=1e-10)
    assert not tests["positive_room"][-1]
