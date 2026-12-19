from types import SimpleNamespace

import numpy as np
import pytest

from experiments.novel_bge_read import forward
from src.novel_bge import DIM, comparisons, margins, probes, qualify
from src.novel_control_place import flat_blocks


def test_comparison_order_and_before_reduction():
    q = np.array([[1, 0], [0, 2]], dtype="f")
    d = np.array([[10, 10], [4, 0], [0, 8]], dtype="f")
    v = comparisons(q, d, np.array([0, 2, 3]))
    assert np.array_equal(v["instruct"], [[1, 0]])
    assert np.array_equal(v["instruct_ip"], [[10, 0]])
    assert np.allclose(v["plain"], [[2 ** (-0.5), 1]])
    assert np.array_equal(v["plain_ip"], [[20, 16]])
    with pytest.raises(ValueError):
        comparisons(q, d, np.array([0, 2, 2, 3]))
    with pytest.raises(ValueError):
        comparisons(q * 0, d)


def test_cutoff_margin_matches_flat_selection():
    a = np.array([np.arange(10), np.zeros(10)])
    m = margins(a)
    k, c, t = flat_blocks(a, np.r_[np.arange(10) * 350, 3200])
    assert np.array_equal(k, [np.arange(3, 10), np.arange(7)])
    assert np.array_equal(c[:, 0], [2150, 2450])
    assert m["tiny"] == m["ties"] == t == 1


def test_probe_shapes_and_failure():
    doc = SimpleNamespace(tokens=np.full(9000, 100), queries=[np.array([101, 102, 102])] * 4)
    seen = set()
    for x, mask in probes(doc):
        assert np.all(x[~mask] == 0) and np.all(x[mask] > 0)
        seen.add(x.shape[1])
    assert {63, 64, 65, 352, 512} <= seen
    d = np.eye(2, DIM)
    bad = d.copy()
    bad[1, 0] = 0.002
    assert qualify("fp32", d, d, d, d)["passed"]
    assert not qualify("fp32", d, d, bad, d)["passed"]
    assert not qualify("fp32", d, bad, d, d)["passed"]
    assert not qualify("fp32", d, d, d, bad)["passed"]


def test_lengths_and_back_permutation():
    class Reader:
        def predict(self, x, visible):
            assert np.array_equal(visible, x > 0)
            return np.repeat(x[:, :1], DIM, axis=1)

    inp = [np.full(3 + (23 - i) % 7, i + 1) for i in range(23)]
    a, r, _ = forward(Reader(), inp)
    assert np.array_equal(a[:, 0], np.arange(1, 24))
    assert r["tokens"] == sum(map(len, inp)) and r["batches"] == 2
