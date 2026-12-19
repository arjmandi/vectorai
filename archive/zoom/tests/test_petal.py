from dataclasses import replace

import numpy as np
import pytest

from src.petal import blocks, pad


def reader(ids, positions, mask):
    rng = np.random.default_rng(42)
    h = rng.normal(size=(23, 6))[ids]
    rope = positions[:, None] * np.array([0.7, 0.1, 0.03])
    c, s = np.cos(rope), np.sin(rope)

    def twist(v):
        a, b = np.split(v, 2, axis=-1)
        return np.concatenate([a * c - b * s, b * c + a * s], axis=1)

    for _ in range(3):
        q, k, v = [h @ rng.normal(size=(6, 6)) * 0.3 for _ in range(3)]
        logits = twist(q) @ twist(k).T
        w = np.exp(np.where(mask, logits, -np.inf))
        h = np.tanh(h + (w / w.sum(axis=1, keepdims=True)) @ v)
    return h


@pytest.mark.parametrize("cap", [1, 5, 11, 30, 192])
def test_shared_and_unshared_are_equivalent(cap):
    rng = np.random.default_rng(178)
    rows = [[4], [4, 2], [4, 2, 8], [4, 2, 8], [4, 2, 8, 7], [2, 4, 9], [7]]
    for i in range(80):
        rows.append([4, 2] + rng.integers(23, size=(1 + i % 19)).tolist())
    out = []
    for j, t in blocks(rows, cap):
        assert len(out) == j
        assert t.count >= len(t.ids)
        assert len(t.ids) <= cap or len(t.leaves) == 1
        out.extend(reader(t.ids, t.positions, t.mask)[t.leaves])
    for q, r in zip(rows, out, strict=True):
        e = reader(q, np.arange(len(q)), np.tri(len(q), dtype=bool))[-1]
        np.testing.assert_allclose(e, r, atol=2e-14)
    assert rows == [q for j, g in pad(rows, cap) for q in g]


def test_witness_of_sibling_contamination():
    rows = [[4, 2, 17], [4, 2, 8], [4, 2, 8], [4, 2], [4]]
    ((_, t),) = blocks(rows, 128)
    assert len(t.ids) == 7 and t.count == 12
    assert t.positions[t.leaves].tolist() == [2, 2, 2, 1, 0]
    bad = t.mask.copy()
    bad[t.leaves[1], t.leaves[0]] = True
    with pytest.raises(ValueError):
        replace(t, mask=bad).verify(rows)
    with pytest.raises(ValueError):
        replace(t, positions=np.arange(len(t.ids))).verify(rows)
    with pytest.raises(ValueError):
        list(blocks([[]], 1))
