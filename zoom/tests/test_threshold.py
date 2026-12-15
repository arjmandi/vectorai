from itertools import product

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from src.threshold import ImpactIndex, blocks, certify, solution


@pytest.mark.parametrize("seed", range(28))
def test_best_residual(seed):
    rng = np.random.default_rng(seed)
    parts = [sorted(rng.integers(1, 18, rng.integers(0, 7)), reverse=True) for _ in range(3)]
    weights = rng.integers(0, 10, 3).tolist()
    for x in parts:
        u = blocks(x)
        assert sum(b for _, b in u) == len(x)
        assert sum(a for a, _ in u) == max([0, *x])
        for (g, w), (j, y) in zip(u, u[1:], strict=False):
            assert g * y > j * w
    feasible = []
    for levels in product(*(range(len(x) + 1) for x in parts)):
        rest = sum(
            f * (int(x[k]) if k < len(x) else 0)
            for k, x, f in zip(levels, parts, weights, strict=True)
        )
        feasible.append((rest, sum(levels)))
    for price in [0, 0.5, 2, 3.2, 4, 12, 16, 20, 100]:
        count, bound = solution(parts, weights, price)
        assert np.isclose(bound + sum(count) * price, min(y + price * x for y, x in feasible))


@pytest.mark.parametrize("seed", range(42))
def test_search(seed):
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 70, size=(rng.integers(2, 70), rng.integers(2, 90)))
    raw[rng.uniform(size=raw.shape) < 0.6] = 0
    raw[:, 0] = 0
    raw[:, -1] = 9
    idx = ImpactIndex.from_csr(csr_matrix(raw), bits=[2, 4, 8, 16, 24][seed % 5])
    q = rng.integers(0, 6, (5, raw.shape[1]))
    q[0] = 0
    q[1] = 0
    q[1, -1] = 815
    batch = idx.inputs(csr_matrix(q))
    expected = idx.accumulate(batch)
    winners = expected == expected.max(1, keepdims=True)
    ref = np.zeros_like(winners)
    cost = []
    for i in range(len(q)):
        best, path = certify(idx.n, idx.columns(batch, i))
        ref[i, best] = 1
        assert all(g[3] >= 0 and g[3] >= s[3] for g, s in zip(path, path[1:], strict=False))
        cost.append(sum(b[2] for b in path))
    assert np.array_equal(ref, winners)
    engine = idx.native()
    for mode in ("full", "raw", "heap", "sorted", "bucket"):
        for interval in (1, 8, 64):
            direct, stats = engine.run(*batch, mode, interval, 2)
            assert np.array_equal(winners, direct)
            assert np.all(stats[:, 1] <= stats[:, 0])
            assert np.all(stats >= 0)
            if mode == "full":
                assert np.all(stats[:, 1] == stats[:, 0])
    c = idx.columns(batch, 2)
    if c:
        _, steps = certify(idx.n, c)
        if steps:
            assert steps[-1][3] == 0 or steps[-1][4] - steps[-1][5] > steps[-1][3]


def test_common_cases():
    col = [[1, 1, 1, 1], [9, 9, 8], [6, 2, 1]]
    assert blocks(col[0]) == [(1, 4)]
    assert blocks(col[1]) == [(9, 3)]
    assert blocks(col[2]) == [(4, 1), (2, 2)]
    with pytest.raises(ValueError):
        blocks([1, 2])
    with pytest.raises(ValueError):
        ImpactIndex.from_csr(csr_matrix([[-1], [1]]))
    idx = ImpactIndex.from_csr(csr_matrix([[2, 1], [1, 1]]))
    engine = idx.native()
    for args in [
        ([0, 2], [0], [1]),
        ([0, 1], [0], [0]),
        ([0, 1], [-1], [1]),
        ([0, 1], [1], [2**20 + 1]),
    ]:
        with pytest.raises(ValueError):
            engine.run(*[np.array(t) for t in args], "full")
    q = idx.inputs(csr_matrix([[200, 0]]))
    z, work = engine.run(*q, "heap", 1)
    assert np.array_equal(z, [[1, 0]]) and work.shape == (1, 3)
