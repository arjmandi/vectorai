import numpy as np

from src.ironwood import INF
from src.ironwood_pair import demand


def test_minimum_integer_cap_keeps_unreachable_draws_and_repeats_books():
    rng = np.random.default_rng(550)
    w = rng.multinomial(4, [0.25] * 4, 300)
    z = rng.integers(0, INF + 1, (4, 30, 3), dtype="i")
    z[:, 19:, 2] = INF
    y = rng.integers(0, 121, (len(w), 3))
    result = demand(z, y, w)
    for i, v in enumerate(w):
        a = np.sort(np.repeat(z, v, axis=0).reshape(-1, 3), axis=0)
        q = [a[t - 1, j] if t else 0 for j, t in enumerate(y[i])]
        assert result[i].tolist() == [*q, max(q)]
