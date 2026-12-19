from itertools import combinations_with_replacement

import numpy as np

from src.chicory import constraints
from src.lupine import Layout
from src.mulberry import Page


def test_counterfactual_witnessed_without_crossing_or_mixing():
    rng = np.random.default_rng(411)
    for _ in range(7):
        p = Page(
            np.array([1, 1, 3, 4, 5, 6, 8]),
            np.array([2, 1, 10, 0, 9, 17, 2]),
            ((0, 6), (0, 5), (2, 7), (4, 7), (3, 7)),
        )
        a = Layout.make(p)
        raw = rng.normal(size=a.mask.shape)
        for k in (2, 3):
            sets = []
            values = []
            for x in combinations_with_replacement(range(len(a.position)), 2 * k):
                z = np.asarray(x).reshape(k, 2)
                if np.any(z[1:, 0] <= z[:-1, 1]):
                    continue
                v = a.restore(z)
                if p.witness(v, 30):
                    sets.append(z)
                    values.append(raw[z[:, 0], 0].sum() + raw[z[:, 1], 1].sum())
            assert sets
            items = np.stack(sets)
            for ref in items:
                fix = (items[:, 0, 0] == ref[0, 0]) & (items[:, -1, 1] == ref[-1, 1])
                starts = (items[:, :, 0] == ref[:, 0]).all(1)
                ends = (items[:, :, 1] == ref[:, 1]).all(1)
                expected = [
                    np.max(np.asarray(values)[mask])
                    for mask in (fix, starts, ends, fix & starts, fix & ends, starts & ends)
                ]
                assert np.allclose(
                    expected, constraints(a, raw, a.restore(ref)), atol=1e-12, rtol=0
                )
