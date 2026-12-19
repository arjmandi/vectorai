import numpy as np
import pytest

from src.history_field import Memory, sequence, solve, stimulus


@pytest.mark.parametrize("seed", range(32))
def test_reduced(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(1, 80)
    state = Memory(n)
    for _ in range(rng.integers(1, 9)):
        state.observe(rng.random((n, 4)))
    a = state.operator()
    x = rng.random((n, 4))
    np.testing.assert_allclose(a.sum(1), 1)
    u = solve(a, x)
    v = solve(a, x, dense=True)
    np.testing.assert_allclose(u, v, atol=1e-12, rtol=1e-12)
    once, y = solve(a, x, beta=0)
    np.testing.assert_allclose(y, once, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("seed", range(44))
def test_causal(seed):
    rng = np.random.default_rng(seed)
    h, n = rng.integers(4, 17), rng.integers(24, 480)
    x = rng.random((h, n, 4))
    order = rng.permutation(h)
    permute = rng.permutation(n)
    j = int(rng.integers(1, h))
    probe = order[:j]
    out, fee = sequence(x, order, permute)
    shuffled = x.copy()
    shuffled[order[j:]] = rng.random((h - j, n, 4))
    y, _ = sequence(shuffled, order, permute)
    z, _ = sequence(x[probe], shuffle=permute)
    for a, b, c in zip(out, y, z, strict=True):
        np.testing.assert_array_equal(a[probe], b[probe])
        np.testing.assert_array_equal(a[probe], c)
        assert np.all(a[order[0]] == 0)
    assert fee == n * 7 * 8 + min(96, n) * h * 8
    # The current input does not affect its *prior* features.
    np.testing.assert_array_equal(out[0][order[j]], y[0][order[j]])


@pytest.mark.parametrize("seed", range(11))
def test_independent_inputs(seed):
    rng = np.random.default_rng(seed)
    n = 121
    x = rng.uniform(-1, 1, (4, n, 58)).astype("f")
    d = rng.random((4, n, 2)).astype("f")
    v = rng.random((4, n, 32)).astype("f2")
    for args in [(x,), (x, d, v)]:
        out = stimulus(*args)
        np.testing.assert_array_equal(out[:1], stimulus(*[a[:1] for a in args]))
        assert out.min() >= 0 and out.max() <= 1
    zero = Memory(n)
    zero.observe(np.zeros((n, 4)))
    assert np.isclose(zero.rows[0].sum(), 1)


def test_errors():
    for value in (0, -1, 1 << 32):
        with pytest.raises(ValueError):
            Memory(value)
    with pytest.raises(ValueError):
        Memory(3, [0, 0, 1])
    with pytest.raises(ValueError):
        sequence(np.zeros((4, 5, 4)), order=[0, 1, 1, 3])
    with pytest.raises(ValueError):
        Memory(10).observe(np.full((10, 4), np.inf))
    with pytest.raises(ValueError):
        Memory(17).read(np.zeros((15, 4)))
