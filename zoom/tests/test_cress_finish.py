import numpy as np
import pytest

from experiments.cress_finish import check_cost, check_length
from src.cress_access import Archive, Request
from src.cress_finish import PAID, adaptive, execute, final_scores, menu, pick, purchase, shuffled
from src.cress_order import NAMES


def example():
    rng = np.random.default_rng(108)
    groups = np.array([0, 2, 1, 1, 3, 7, 5, 4, 6, 6])
    edges = (np.eye(3, dtype=bool), np.ones((3, 4), bool))
    prompt = np.arange(8) + 10
    q = Request(
        edges,
        np.array([[0, 0, 1], [1, 1, 2], [2, 2, 3], [2, 2, 0], [1, 0, 2]]),
        groups,
        prompt,
        None,
        rng.random((10, 2)),
    )
    x = rng.integers(1, 18, (8, len(PAID)))
    view = Archive(groups, rng.random((10, 2)), x[groups])
    sequence = np.tile(np.arange(8), (len(NAMES), 1))
    path = np.tile([2, 5, 7], (len(NAMES), 9, 1))  # prompts 1, 7 and 4
    return q, view, sequence, path


def test_all_prefixes_against_charged_individual_reads():
    m = menu()
    q, view, s, t = example()
    n = np.full(len(m.adapt), 4)
    result = purchase(q, s, t, n, n + 1)
    selection, bills = execute(q, view, result)
    assert np.array_equal(result.paid[m.adapt[0]], [1, 1, 1, 1, 1, 0, 0, 1])
    assert np.array_equal(result.paid[m.shuffle[0]], [1, 1, 1, 1, 1, 0, 0, 1])
    assert np.all(bills[m.exact, 3] == np.minimum(8, m.value[m.exact] + 3))
    assert np.all(bills[:, :3].sum(1) == bills[:, 3])
    assert np.all(bills[m.full, 3] == 8)
    for j in np.random.default_rng(4).choice(len(m.refs), 170, replace=False):
        got = check_cost(q, view, result.paid[m.refs[j]], selection, j)
        assert np.array_equal(bills[m.refs[j], -3:], got)
    rows = [i for i, c in enumerate(m.choices) if c.plan.kind == "all" and c.reader != "predicted"]
    check_length(q, view, selection, rows)


def test_mask_poisons_every_unread_score_after_stopping():
    m = menu()
    q, view, s, t = example()
    n = np.ones(len(m.adapt), int)
    r = purchase(q, s, t, n, n + 1)
    x = final_scores(view)[m.columns]
    expected = pick(q, r.paid[m.refs], x)
    visible = r.paid[m.refs][:, q.groups]
    for v in (1e7, -1e7, np.nan):
        assert np.array_equal(expected, pick(q, r.paid[m.refs], np.where(visible, x, v)))
    with pytest.raises(ValueError):
        pick(q, np.zeros_like(r.paid[m.refs]), x)


def test_threshold_units_and_shuffle():
    x = np.arange(8, 0, -1) / 1000.0
    z = adaptive(np.tile(x, (len(NAMES), 1)))
    np.testing.assert_array_equal(z[:7], [8, 7, 6, 4, 0, 0, 0])
    for n in range(2, 34):
        a = shuffled(18, n)
        assert np.array_equal(np.sort(a), np.arange(n)) and not (a == np.arange(n)).any()
