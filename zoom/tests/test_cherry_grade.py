import numpy as np

from src.cherry_grade import Work, lengths


def test_compact_payment_depends_on_actual_candidates():
    y = np.array([[389, 100, 100, 100, 100, 100, 100, 100], [120] * 8])
    q = np.array([20, 12])
    lead = np.array([0, 2])
    lengths_all, one = lengths(dict(lengths=y, question=q), lead)
    assert one.tolist() == [361, 120]
    order = np.tile(np.arange(8), (2, 1))
    choices = np.full((2, 9), 8)
    choices[:, 1] = [0, 8]
    work = Work(order, lead, choices, lengths_all, q, np.ones((2, 9, 2), int))
    a = work.count("address", np.ones(2, int), np.ones(2, int))
    assert a["compact"] == 1 and a["active_tokens"] == 120 and a["question_tokens"] == 12
    b = work.count("local", np.ones(2, int), np.ones(2, int))
    assert b["compact"] == 2 and b["active_tokens"] == 481 and b["question_tokens"] == 32
    c = work.count("full", np.ones(2, int), np.ones(2, int))
    assert c["compact"] == 16 and c["active_tokens"] == 2021 and c["question_tokens"] == 256
