import numpy as np

from src.marigold_menu import ACCESS, ROUTES
from src.marigold_select import SHAPE, option_sets, pick


def test_rank_limits_when_one_width_gets_worse_and_when_an_independent_control_wins():
    names = (
        [f"m{j}" if j < 348 else f"m{j}__independent" for j in range(435)]
        + list(ACCESS)
        + list(ROUTES)
    )
    flags = option_sets(names)
    t = np.zeros((16, *SHAPE, 3, 3))
    t[:, 0, 0, 350] = 10
    t[:, -1, 0, 3] = 11
    t[:, -1, 0, 4] = 19
    t[:, -1, 0, 4, 0, 2] = 8
    for j in (435, 348):
        t[:, -1, 0, j] = 25
    out = pick(t, names)
    assert out[-2]["name"].endswith("m3") and out[-1]["name"].endswith("m4")
    assert all(flags["nominal"][k["index"]] for k in out)
