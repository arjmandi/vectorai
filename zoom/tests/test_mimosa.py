from types import SimpleNamespace

import numpy as np
import pytest

from src.mimosa import CLS, SEP, UNK, Batch, encode, fuse, pieces, windows


def test_window_ownership_and_economy():
    rng = np.random.default_rng(591)
    for n in (1, 18, 75, 312, 3001):
        for budget in (120, 240, 408):
            sizes = rng.integers(1, 13, size=n)
            intervals = list(windows(sizes, budget))
            counts = np.zeros(n, "i")
            for a, b, u, v in intervals:
                counts[u:v] += 1
                assert a <= u < v <= b and sizes[a:b].sum() <= budget
                assert a == 0 or sizes[a - 1 : b].sum() > budget
                assert b == n or sizes[a : b + 1].sum() > budget
            assert np.all(counts == 1)
    with pytest.raises(ValueError):
        list(windows([13] * 10, 108))


class Tiny:
    def encode(self, text, body=None, add_special_tokens=False):
        if body is not None:
            prefix = self.encode(text).ids
            data = self.encode(body).ids
            assert add_special_tokens
            return SimpleNamespace(
                ids=[CLS, *prefix, SEP, *data, SEP],
                type_ids=[0] * (len(prefix) + 2) + [1] * (len(data) + 1),
            )
        offsets = [(i, i + 1) for i, x in enumerate(text) if x not in " -"]
        return SimpleNamespace(
            offsets=offsets,
            ids=[104 + a % 7 for a, _ in enumerate(offsets)]
            if text == "?"
            else [117] * len(offsets),
        )


def test_ignorable_word_still_owns_an_address():
    _, p, x, g = pieces("a - bb", Tiny())
    assert p.tolist() == [0, 1, 2, 4] and x.tolist() == [117, UNK, 117, 117]
    assert g.tolist() == [True, False, True, True]
    rows = list(encode("?", "a - bb", Tiny(), 10, 3))
    assert rows[0][0] == (3, 10, 13, 10, 13, 3, 1, 1)
    assert rows[0][2].tolist() == [[3, 3], [4, 4], [5, 6]]
    assert len(list(encode("?", "abc " * 315, Tiny(), 11, 1))) > 1


def test_batch_validation_and_padding():
    index = np.tile(np.arange(5), (30, 1))
    v, _ = fuse([114], np.array([115, 116]))
    meta = np.array([[i, 1, 2, 1, 2, 3, 0, 0] for i in range(150)])
    panel = Batch(
        index,
        meta,
        np.arange(151) * len(v),
        np.arange(151),
        np.tile(v, 150),
        np.tile([3, 4], (150, 1)),
    ).verify()
    x, t = panel.inputs([0, 5, 149], 8)
    assert x[0].tolist() == [CLS, 114, SEP, 115, 116, SEP, 0, 0]
    assert t[1].tolist() == [0, 0, 0, 1, 1, 1, 0, 0]
    panel.meta[5, 3] = 2
    with pytest.raises(ValueError):
        panel.verify()
