import numpy as np
import pytest

from src.alder_read import Plan, acquire
from src.cedar import FAMILIES, Rule
from src.cedar import acquire as direct


@pytest.mark.parametrize("m", [8, 128])
@pytest.mark.parametrize("family", FAMILIES)
def test_complete_policy(family, m):
    rng = np.random.default_rng(108)
    s = rng.normal(size=(64, 32))
    t = rng.normal(size=s.shape)
    for price in (0.001, 0.01, 0.05, 0.1):
        a = []
        b = []

        def ask(log, i, j):
            log.append(list(zip(i, j, strict=True)))
            return t[i, j]

        r = Rule(family, 0.75, 2.0, 0.975, price)
        exact = direct(r, s, lambda i, j, a=a: ask(a, i, j), m)
        policy = Plan(r, m)
        current = acquire(s, lambda i, j, b=b: ask(b, i, j), policy)
        assert a == b
        for key in vars(exact):
            np.testing.assert_array_equal(getattr(current, key), getattr(exact, key))
        repeat = acquire(s, lambda i, j: t[i, j], policy)
        np.testing.assert_array_equal(repeat.counts, current.counts)


def test_another_reply_cannot_affect_first():
    s = np.zeros((4, 10))
    s[:, 1] = [0, 1, 2, 3]
    bought = []

    def decide(prior, paid):
        assert np.all(np.diff(prior, axis=1) <= 0)
        if paid.shape[1] == 0:
            return prior[:, 0].astype(int)
        assert np.all(paid == 1)
        return (prior[:, 0] == 2).astype(int) if paid.shape[1] <= 2 else np.zeros(len(prior), int)

    def ask(i, j):
        bought.append(list(zip(i.tolist(), j.tolist(), strict=True)))
        return np.ones(len(i))

    result = acquire(s, ask, decide)
    assert bought == [[(1, 1), (2, 1), (2, 0), (3, 1), (3, 0), (3, 2)], [(2, 2)]]
    np.testing.assert_array_equal(result.counts, [0, 1, 3, 3])
    assert np.array_equal(result.score[~result.seen], s[~result.seen])


def test_illegal_charge():
    s = np.ones((4, 12))
    for k in (9, -1, 1.3):
        with pytest.raises(ValueError):
            acquire(s, None, lambda p, y, k=k: np.full(len(p), k))
    with pytest.raises(ValueError):
        acquire(s, lambda a, b: np.zeros(len(a) + 1), lambda p, y: np.ones(len(p), int))
