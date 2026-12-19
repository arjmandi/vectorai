import numpy as np
import pytest

from src.scope_size import (
    alone,
    cosine,
    cosine_check,
    growing,
    literal,
    menus,
    positions,
    prompt_means,
    sizes,
)


def sample():
    rng = np.random.default_rng(42)
    ptr = [np.array([0, 5, 7, 9, 13, 16]), np.array([0, 5, 8, 11, 14, 16])]
    owner = np.array([0, 1, 2, 4, 0, 3])
    levels = (1, 2, 4, 5)
    order = menus(5, 192)
    counts = sizes(ptr, order, levels)
    return rng, ptr, owner, levels, order, counts


def test_sizes_are_actual_position_counts_and_every_other_selection_is_common():
    _, p, g, levels, order, n = sample()
    for i in g:
        for j, k in enumerate(levels):
            a = order[i, :k]
            assert a[0] == i
            for z, (u, v) in enumerate([(0, 0), (1, 1), (0, 1), (1, 0)]):
                assert n[z, i, j] == np.diff(p[u])[a[1:]].sum() + np.diff(p[v])[i]
    with pytest.raises(ValueError):
        sizes(p, order, (1, 4, 3, 5))


def test_positive_sums_exact_on_unequal_lengths_with_partial_batch():
    rng, p, g, levels, order, n = sample()
    ptr = np.r_[0, np.cumsum(rng.integers(1, 6, 4 * len(g)))]
    own = positions(ptr, g)
    q = rng.normal(size=(len(own), 5))
    k = [rng.normal(size=(t[-1], 5)) for t in p]
    x = growing(q, k, p, own, order, n, levels, 6)
    assert literal(q, k, p, own, order, x, np.arange(len(q)), levels) < 1e-12
    a = alone(q, k, p, own)
    np.testing.assert_allclose(x[0, :, :2], a, atol=1e-13)
    np.testing.assert_allclose(x[0, :, 2:], a[:, ::-1], atol=1e-13)
    mean = prompt_means(x, ptr)
    assert mean.shape == (4, 2, 4, len(g), 4)
    for i in range(len(ptr) - 1):
        np.testing.assert_allclose(
            mean[..., i // 4, i % 4], x[..., ptr[i] : ptr[i + 1]].mean(-1), atol=1e-13
        )


def test_swapped_centers_and_maxima_compare_to_literal():
    rng, p, g, levels, order, n = sample()
    q = rng.normal(size=(4 * len(g), 7))
    d = [rng.normal(size=(5, 7)) for _ in p]
    d[0][0] = d[1][0]
    z = cosine(q, d, p, g, order, n, levels)
    y = cosine_check(q, d, p, g, order, levels)
    np.testing.assert_allclose(z, y, atol=1e-13)
    np.testing.assert_allclose(z[0, 0], z[1, 0], atol=1e-13)
    np.testing.assert_allclose(z[:, :, 0, 0], z[:, :, 2, 0], atol=1e-13)
    np.testing.assert_allclose(z[:, :, 1, 0], z[:, :, 3, 0], atol=1e-13)
