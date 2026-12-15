from collections import Counter

import numpy as np
import pytest

from src.neighbor_live import FIELDS
from src.neighbor_service import DIMS, READERS, paired, schedule, verify_cost


def test_reverse():
    seq = list(schedule(18, 73))
    half = len(seq) // 2
    assert [(i, m) for _, i, m in seq[:half]] == [(i, m) for _, i, m in seq[half:][::-1]]
    assert Counter(seq) == Counter((n, i, m) for n in range(2) for i in range(73) for m in READERS)
    with pytest.raises(ValueError):
        list(schedule(-1, 5))


def fake(n=11):
    texts = ["食"] * 14
    keys = np.broadcast_to(np.arange(8), (n, len(READERS), 8)).copy()
    measure = np.ones((2, n, len(READERS), len(DIMS)))
    measure[..., 0] = 4
    measure[..., 5] = 24
    bills = np.ones((n, len(READERS), len(FIELDS)), "i")
    return measure, keys, bills, texts


def test_checks():
    vals, ids, work, docs = fake()
    verify_cost(vals, ids, work, docs)
    ids[3, 1, 1] = 0
    with pytest.raises(ValueError):
        verify_cost(vals, ids, work, docs)
    ids[3, 1, 1] = 1
    work[0, -1, 1] = 8
    with pytest.raises(AssertionError):
        verify_cost(vals, ids, work, docs)


def test_weight():
    vals, *_ = fake(4)
    books = np.array([35, 37, 44, 37])
    vals[:, 2, READERS.index("live"), :5] *= 2
    rows = paired(books, vals, 211)
    assert len(rows) == 6
    assert all(r["titles"] == 2 and r["estimate"] == pytest.approx(2 / 3) for r in rows)
    assert all(r["upper"] <= 1 and r["lower"] >= 0.5 for r in rows)
