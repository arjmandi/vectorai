import numpy as np

from src import pepper
from src.pepper_grade import choice


def test_select_valid_solve_before_test_scores():
    a = np.full((len(pepper.NAMES), 3), 100)
    use = np.flatnonzero(~pepper.DIRECT & pepper.SAFE)
    a[use] = 0
    a[use[:2]] = [2, 2, 2]
    a[use[2]] = [1, 2, 3]
    assert choice(a) == use[0]
    a[use[2]] = [1, 4, 2]
    assert choice(a) == use[2]
