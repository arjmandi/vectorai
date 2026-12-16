from collections import Counter

import numpy as np
import pytest

from experiments import surplus_scores as s


def test_nested_roles(monkeypatch):
    book = np.repeat(np.arange(19), np.arange(19) + 1)
    x = book[:, None, None].astype(float)
    y = x[:, :, 0] * 0

    def spy(data, label, in_fit, out_of_fit):
        training = set(data[in_fit, 0, 0])
        evaluation = set(data[out_of_fit, 0, 0])
        assert training.isdisjoint(evaluation)
        assert len(training) in (12, 15)
        return np.full((len(label[out_of_fit]), 1), sum(1 << int(i) for i in training), float)

    monkeypatch.setattr(s, "fit", spy)
    for work, inner in s.arrays(book):
        records, pred = s.score_work(book, inner, x, y)
        assert len(records) == 21
        assert np.isnan(pred[:, book == work]).all()
        groups = [set(book[inner == k]) for k in range(6)]
        assert set(Counter(i for group in groups for i in group).values()) == {1}
        for k, q in enumerate(book):
            if q == work:
                continue
            for j in [None, 0, 1, 2, 3, 4, 5]:
                z = pred[0 if j is None else j + 1, k, 0]
                if j == inner[k]:
                    assert np.isnan(z)
                else:
                    used = {i for i in range(19) if int(z) & (1 << i)}
                    forbidden = {work} | groups[inner[k]] | (set() if j is None else groups[j])
                    assert used == set(range(19)) - forbidden


def test_no_missing_work():
    with pytest.raises(ValueError):
        list(s.arrays(np.arange(18)))
