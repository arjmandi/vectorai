import numpy as np
import pytest

from src.guten_inspect import Atoms, full
from src.sparse_paths import Path, cliques, run


def test_maximal_overlaps_match_all_integer_positions():
    g = np.random.default_rng(16)
    for _ in range(400):
        n = int(g.integers(1, 56))
        k = int(g.integers(1, 17))
        left = g.integers(0, n, k)
        right = g.integers(left + 1, n + 1)
        w = int(g.integers(1, n + 1))
        actual = set(cliques(left, right, n, w))
        cand = {tuple(np.flatnonzero((left < x + w) & (right > x))) for x in range(n - w + 1)}
        expected = {a for a in cand if not any(set(a) < set(b) for b in cand)}
        assert actual == expected


def example(rng, n, widths, k, max_weight=25):
    a = rng.integers(0, n, k)
    b = rng.integers(a + 1, n + 1)
    atoms = {}
    bill = np.zeros((k, 2), "i8")
    for j in range(k):
        for t in (0, 1):
            mids = rng.integers(a[j], b[j], int(rng.integers(1, 6)))
            radius = rng.integers(0, np.minimum(mids + 1, n - mids))
            weights = rng.integers(0, max_weight, len(mids))
            bill[j, t] = weights.sum()
            mask = weights > 0
            atoms[j, t] = Atoms(
                np.column_stack((mids - radius, mids + radius + 1))[mask], weights[mask]
            )
    return Path(a, b, n, rng.permutation(k), bill, widths), atoms


@pytest.mark.parametrize("widths", [(1,), (1, 4, 9), (3, 10, 17, 28), (16, 28, 40)])
@pytest.mark.parametrize("max_weight", [1, 2, 23])
def test_complete_purchase_path(widths, max_weight):
    rng = np.random.default_rng(764)
    for _ in range(9):
        n = int(rng.integers(max(widths), 199))
        k = int(rng.integers(2, 13))
        paths, atoms = zip(*(example(rng, n, widths, k, max_weight) for _ in range(4)), strict=True)
        queries = set()

        def ask(i, j, t, c, queries=queries, atoms=atoms):
            for f, g, h, z in zip(i, j, t, c, strict=True):
                assert (f, g, h) not in queries
                assert z == atoms[f][g, h].weight.sum()
                queries.add((f, g, h))
                yield atoms[f][g, h]

        x, gain, stats = run(paths, ask)
        assert len(queries) == stats["expanded"] <= len(paths) * k * 2
        for r, p in enumerate(paths):
            for i in range(k + 1):
                bought = set(p.order[:i])
                v = full([atoms[r][j, int(j in bought)] for j in range(k)], n, widths)
                np.testing.assert_array_equal(x[r, i], v.x)
                np.testing.assert_array_equal(gain[r, i], v.gain)


def test_late_tie_and_invalid_bounds():
    a = np.array([30, 5, 85])
    fees = np.array([[8, 8], [6, 8], [1, 1]])
    p = Path(a, a + 1, 100, [0, 1, 2], fees, [2, 5])
    before = set()

    def ask(i, j, t, c):
        for r, u, v in zip(j, t, c, strict=True):
            before.add((r, u))
            yield Atoms(np.array([[a[r], a[r] + 1]]), np.array([v]))

    with pytest.raises(ValueError):
        p.solution()
    x, _, cost = run([p], ask)
    assert x[0, :, -1].tolist() == [26, 26, 1, 1]
    assert (2, 0) not in before and (2, 1) not in before
    assert cost["solved"] < cost["events"]
    with pytest.raises(ValueError):
        Path(a, a + 1, 100, [0, 0, 2], fees, [2, 5])
