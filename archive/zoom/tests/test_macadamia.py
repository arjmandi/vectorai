import numpy as np

from src import macadamia as m


def test_equal_score_reverts_to_original_retrieval_rank():
    j = np.array([1, 0, 3])
    k = np.array([0, 2, 4])
    x = np.zeros((3, 7))
    y = np.zeros_like(x)
    y[-1, 2] = 0.01
    b = m.best(np.zeros((3, 8)), np.arange(3), j, k, x, y)
    assert b.tolist() == [False, True, False]


def test_unseen_source_cannot_claim_overlap_with_the_paid_source():
    p = np.tile([0.7, 0.1, 0.05, 0.05, 0.03, 0.03, 0.02, 0.02], (2, 1))
    loc = np.tile(np.arange(8), (2, 1))
    j = np.array([0, 1])
    v = np.full(2, 0.5)
    same = np.array([[1.0, 1.0, 0.4], [1.0, 1.0, 0.9]])
    assert m.compact_needed(m.PEAK, p.argmax(1), j).tolist() == [False, True]
    for k in (m.PEAK, m.SPLIT):
        a = m.return_rule(k, p, loc, j, v, v, v, v, same)
        other = same.copy()
        other[1, 2] = 0.0
        assert np.array_equal(a, m.return_rule(k, p, loc, j, v, v, v, v, other))
    assert m.return_rule(m.PEAK, p, loc, j, v, v, v, v, same)[0]


def test_split_can_prefer_compact_at_an_already_read_site():
    p = np.tile([0.7, 0.1, 0.05, 0.05, 0.03, 0.03, 0.02, 0.02], (2, 1))
    loc = np.tile(np.arange(8), (2, 1))
    j = np.array([0, 0])
    v = np.full(2, 0.5)
    same = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    assert m.compact_needed(m.SPLIT, p.argmax(1), j).all()
    assert m.return_rule(m.SPLIT, p, loc, j, v, v, v * 0, v * 2, same).tolist() == [False, True]


def test_leader_omission_including_empty_string_and_normalized_ties():
    p = np.tile([0.7, 0.1, 0.05, 0.05, 0.03, 0.03, 0.02, 0.02], (3, 1))
    loc = np.tile(np.arange(8), (3, 1))
    v = np.array([0.0, 0.9, 0.8])
    same = m.shared(["", "a b", "a b"], ["b", "a b", "a a b"], str.split)
    assert same.tolist() == [[0.0, 1.0, 0.0], [1.0, 1.0, 1.0], [1.0, 1.0, 0.8]]
    u = m.return_rule(m.PEAK, p, loc, np.zeros(3, int), v + 0.01, v + 0.01, v, v, same)
    assert u.all()
