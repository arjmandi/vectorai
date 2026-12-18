from types import SimpleNamespace

import numpy as np

from src.mint import direct, overlap, risk, words


def test_repeated_and_empty_terms():
    assert overlap(words([]), words([])) == 0.0
    assert overlap(words(["a", "a", "b"]), words(["b", "a", "c"])) == 2 / 3


def test_reliability_cost():
    rng = np.random.default_rng(8731)
    profiles = []
    scores = []
    n = [1, 4, 383, 30, 31, 25, 129, 5]
    for m in n:
        x = rng.normal(size=(1 + m, 2)).astype("f")
        table = x[1:, 0, None] + x[None, 1:, 1]
        possible = np.triu(np.tril(np.ones_like(table, dtype=bool), k=29))
        i, j = np.unravel_index(np.where(possible, table, -np.inf).argmax(), table.shape)
        profiles.append(x)
        scores.append([0, i, j + 1, table[i, j], x[0].sum(), 0])
    data = SimpleNamespace(
        points=np.vstack(profiles),
        ptr=np.r_[0, np.cumsum(np.array(n) + 1)],
        answer=np.array(scores),
    )
    actual, _, _ = risk(data)
    for i, x in enumerate(profiles):
        expected = direct(x, scores[i])
        np.testing.assert_allclose(actual[0, i], expected, atol=1e-10)
