import numpy as np
import pytest

from src.cumin_train import SEED, batches, decode, peak, performance, tensors


def test_batches_and_rate():
    lengths = np.random.default_rng(SEED).integers(3, 257, 5783)
    ids = np.arange(len(lengths))
    a = batches(ids, lengths, True)
    repeat = batches(ids, lengths, True)
    assert all(np.array_equal(x, y) for x, y in zip(a, repeat, strict=True))
    assert np.array_equal(np.sort(np.concatenate(a)), ids)
    rates = np.array([peak(i, 1000) for i in range(1000)])
    assert np.all(np.diff(rates[:80]) > 0) and np.all(np.diff(rates[79:]) < 0)
    assert rates.max() == 2.5e-5 and rates.min() > 0


def test_visible_mask():
    pytest.importorskip("torch")
    data = dict(
        ids=np.array([101, 52, 102, 0, 9, 102, 101, 44, 102, 13, 102]),
        ptr=np.array([0, 6, 11]),
        desc=np.array([[3, 4, 4], [3, 3, 3]]),
    )
    x, visible, y = tensors(data, np.array([0, 1]))
    assert x["attention_mask"].tolist() == [[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0]]
    assert x["token_type_ids"].tolist() == [[0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 0]]
    assert visible.tolist() == [
        [False, False, False, True, True, False],
        [False, False, False, True, False, False],
    ]
    assert y.tolist() == [[4, 4], [3, 3]]


def test_exact_endpoints():
    a, b = np.random.default_rng(42).normal(size=(2, 6, 122))
    pred = decode(a, b)
    for i, (lft, end) in enumerate(pred):
        best = max(a[i, j] + b[i, k] for j in range(122) for k in range(j, min(j + 30, 122)))
        assert a[i, lft] + b[i, end] == best
    assert (performance(pred, pred) == 1).all()
