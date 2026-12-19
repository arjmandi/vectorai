import numpy as np
from pairs import SCENES
from pairs_score import pair_statistics


def test_need_both_correct():
    a = {"predictions": np.full((SCENES, 6), "yes"), "grades": np.ones((SCENES, 6, 4))}
    b = {"predictions": np.full((SCENES, 6), "yes"), "grades": np.zeros((SCENES, 6, 4))}
    first = pair_statistics(a, b)
    assert first["accuracy"].mean() == 0.5
    assert first["both"].sum() == first["changed"].sum() == first["both_strict"].sum() == 0
    b["grades"][:, :, 0] = 1
    b["predictions"][:] = "no"
    second = pair_statistics(a, b)
    assert second["accuracy"].mean() == second["both"].mean() == 1
    assert second["changed"].mean() == 1 and second["both_strict"].mean() == 0
