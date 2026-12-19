"""Intervention parity and evidence failures on synthetic short arrays."""

import numpy as np
import pytest
from scope_sources import grouped, swap
from scope_stage import evidence


def test_quadruple():
    initial = np.asarray([3, 5, 7, 9, 10, 5, 12, 14], int)
    info = dict(
        spans=dict(
            subject=[[0, 1], [4, 5]],
            aux=[[1, 2], [5, 6]],
            adv=[[2, 3], [6, 7]],
            next=[[3, 4], [7, 8]],
        ),
        supports=[[0, 4], [4, 8]],
    )
    neg = np.arange(20) == 7
    for j in range(4):
        x = initial.copy()
        if j & 1:
            swap(x, info["spans"]["subject"])
        if j & 2:
            swap(x, info["spans"]["adv"])
        np.testing.assert_array_equal(np.sort(initial), np.sort(x))
        index = int(np.flatnonzero(x == 7)[0])
        assert x[index - 2] == (3 if j in (0, 3) else 10)
        right = evidence(x, x, info, neg)
        assert right["support"] == right["relation"] == right["negative"] == 1
        guessed = evidence(x, initial, info, neg)
        assert guessed["support"] == int(j == 0)
        assert guessed["lost"] == guessed["added"] == int(j >= 2)
        assert guessed["subject"] == int(not j & 1)
    with pytest.raises(ValueError):
        swap(initial, [[0, 3], [2, 5]])
    with pytest.raises(ValueError):
        swap(initial, [[0, 2], [4, 5]])


def test_group_transitive():
    rows = []
    for a, b, signals in [
        (1, 1, {b"a"}),
        (2, 2, {b"a", b"b"}),
        (3, 3, {b"b"}),
        (3, 4, set()),
        (4, 4, set()),
        (5, 5, {b"x"}),
    ]:
        rows.append((None, dict(source_question="s" + str(a), prompt_pair="p" + str(b)), signals))
    assert grouped(rows) == [0, 0, 0, 0, 0, 5]
