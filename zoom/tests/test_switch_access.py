import numpy as np
import pytest

from src.switch_access import aggregates, classes, examine, extra, opened


def test_cap_excludes_hidden_suffix_and_repeats():
    a = np.array([[1, 0, 2], [0, -1, -1], [1, 1, -1]])
    assert opened(a, np.array([2, 0, 1])).tolist() == [
        [True, True, False],
        [False] * 3,
        [False, True, False],
    ]
    for n in [[1, 2, 1], [1, 0, 2], [-1, 0, 1], [4, 0, 1]]:
        with pytest.raises(ValueError):
            opened(a, np.array(n))


def test_single_correct_passage_charged_even_when_not_picked():
    old = np.array([[0.4, 0.0], [0.6, 0.0], [0.2, 0.0], [0.7, 1.0], [0.8, 0.0]])
    gold = np.array([[1, 0], [1, 0], [0, 1], [1, 0], [0, 1]], bool)
    active = np.array([[0, 1], [0, 0], [0, 0], [1, 0], [0, 0]], bool)
    reply = np.zeros((5, 2, 2))
    reply[:, :, 1] = gold
    reply[:, :, 0] = 1
    reply[gold, 0] = [0.8, 0.4, 0.2, 0.9, 1]
    hard = np.array([1, 1, 1, 1, 0], bool)
    add, switch, x, bound = extra(old, active, gold, hard, reply)
    assert add.tolist() == [True, True, True, False, False]
    assert switch.tolist() == [True, False, True, False, False]
    assert x.tolist() == [[0.8, 1], [0.6, 0], [0.2, 1], [0.7, 1], [0.8, 0]]
    assert bound[1].tolist() == [0.6, 1]
    totals = aggregates(np.arange(5), hard.astype(int) * 2, x, active.sum(1), add, switch, old)
    assert totals[:, 4:].sum(0).tolist() == [5, 4, 3, 2, 1]
    with pytest.raises(ValueError):
        extra(old, active, ~gold, hard, reply)


def test_opening_orders_stable_and_never_see_labels():
    n = 200
    p = np.full((n, 8), 0.125)
    offers = np.arange(n, dtype=float)
    t = np.zeros(n, bool)
    t[[0, 26, 27, 190, 191]] = True
    cov = examine(offers, p, (t, ~t, t & t))
    assert cov[0, 0].tolist() == [5, 2, 4, 173, 200, 200]
    assert cov[1, 0].tolist() == cov[2, 0].tolist() == [5, 2, 4, 28, 192, 192]
    p[-1, :] = 0
    p[-1, 0] = p[-1, 1] = 0.5
    p[-2, :] = 0
    p[-2, 0] = 1
    tail = np.arange(n) == n - 1
    cov = examine(offers, p, (tail, ~tail, tail & ~tail))
    assert cov[:, 0, 5].tolist() == [1, 199, 199]
    assert not cov[:, 2].any()


def test_stages_preserve_cases_without_a_source():
    gold = np.array([[0, 0], [0, 1], [1, 0], [0, 1]], bool)
    active = np.array([[1, 1], [0, 0], [0, 1], [0, 1]], bool)
    a = classes(active, gold, np.arange(4), np.array([0, 1, 0, 1], bool))
    assert a[4].tolist() == [[1, 2, 1], [1, 0, 1]]
    assert a[5].tolist() == [[1, 0, 1], [1, 0, 1]]
    assert a[6].tolist() == [[0, 1, 1], [0, 0, 1]]
    assert a[7].tolist() == [[0, 1, 0], [0, 0, 0]]
