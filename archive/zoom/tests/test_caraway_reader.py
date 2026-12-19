from itertools import product

import numpy as np

from src.caraway_reader import MISSING, Sample, crop


def test_longest_crop():
    for n in range(1, 6):
        for count in product((0, 1, 3), repeat=n):
            for m in range(n):
                for cap in (1, 2, 4, 5):
                    feasible = [
                        (i, j)
                        for i in range(m + 1)
                        for j in range(m + 1, n + 1)
                        if 0 < sum(count[i:j]) <= cap
                    ]
                    answer = max(feasible, key=lambda p: (p[1] - p[0], -p[0]), default=(0, 0))
                    assert crop(count, m, cap) == answer


def test_physical_positions():
    z = Sample(0, 97, 101, list(range(12)), 5, np.array([2, 0, 1, 3]), 3)
    v = np.arange(24).reshape(12, 2)
    assert np.array_equal(z.gather(v), [[10, 13], [MISSING, MISSING], [14, 15], [16, 21]])
