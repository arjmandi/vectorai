"""State-only agreement costs can favor different measurement schedules."""

import numpy as np
import pytest

pytest.importorskip("mlx.core")
from number_fit import costs, flags, key, select


class Public:
    def get_vocab_size(self):
        return 6

    def decode(self, indices, *, skip_special_tokens):
        assert len(indices) == 1 and not skip_special_tokens
        return ["eat", " 1986", "C4", "２０", "november", "July"][indices[0]]


def test_marker_public_only():
    mark = flags(Public())
    np.testing.assert_array_equal(mark, [False, True, True, True, False, False])


def test_lost_and_spurious_numbers_count_once():
    z = np.zeros((5, 6), "f4")
    labels = np.array([0, 1, 2, 0, 4])
    ids = np.array([1, 0, 3, 5, 4])
    row = costs(z, z, 42, ids, labels, flags(Public()))
    assert row == dict(mismatch=4, digit_mismatch=3, sse=0.0, loss=0.8)


def test_selectivity_and_order():
    choices = [dict(digit_mismatch=n, loss=x) for n, x in [(1, 0.2), (0, 0.5), (0, 0.3), (0, 0.3)]]
    assert select(choices, "base") == 0
    assert select(choices, "digits") == 2
    with pytest.raises(ValueError):
        key(choices[1], "held")
    for i in range(32):
        rng = np.random.default_rng(i)
        rows = [
            dict(digit_mismatch=int(d), loss=float(rng.random())) for d in rng.integers(0, 8, 8)
        ]
        a, b = [rows[select(rows, aim)] for aim in ("base", "digits")]
        assert a["loss"] <= b["loss"] and b["digit_mismatch"] <= a["digit_mismatch"]
        assert a["digit_mismatch"] != b["digit_mismatch"] or a == b
