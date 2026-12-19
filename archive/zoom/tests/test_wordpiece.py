from types import SimpleNamespace
import pytest
import numpy as np

from src.wordpiece import Pieces


def test_markers_and_lengths():
    x = Pieces.__new__(Pieces)
    x.drop = {7}
    for doc in (True, False):
        for size in (0, 1, 28, 29, 30, 297, 298, 312):
            raw = [101] + [4] * size + [102]
            y, clipped = x.codes(raw, doc)
            k = 297 if doc else 29
            ref = [101, 2 if doc else 1] + [4] * min(k, size) + [102]
            if not doc:
                ref += [103] * (32 - len(ref))
            assert y == ref and clipped == (size > k)
    assert x.codes([101, 7, 9, 7, 102], True)[0] == [101, 2, 9, 102]
    assert x.codes([101, 7, 9, 7, 102], False)[0][:6] == [101, 1, 7, 9, 7, 102]
    with pytest.raises(ValueError):
        x.codes([101], True)


def test_cut_before_mask_and_offsets():
    x = Pieces.__new__(Pieces)
    x.drop = {7}
    streams = ([101] + [7] * 297 + [12, 102], [101, 3, 4, 102], [101, 102])
    x.tokenizer = SimpleNamespace(encode_batch=lambda t: [SimpleNamespace(ids=z) for z in t])
    ids, p, n = x.many(streams)
    assert n == 1
    np.testing.assert_array_equal(p, [0, 3, 8, 11])
    np.testing.assert_array_equal(ids, [101, 2, 102, 101, 2, 3, 4, 102, 101, 2, 102])
    with pytest.raises(ValueError):
        x.many([])
