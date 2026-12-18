import mlx.core as mx
import numpy as np
import pytest

from src.myrtle_bucket import gather


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernel")
@pytest.mark.parametrize("dtype", [mx.float32, mx.float16])
def test_buckets_receive_exactly_their_derivatives(dtype):
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(160 * 1024**2)
    try:
        rng = np.random.default_rng(445)
        for n, m, d in [(1, 41, 97), (23, 1, 79), (19, 28, 44), (184, 184, 352)]:
            for side in (-1, 1):
                indices = np.sort(rng.integers(0, d, (n, m), dtype="i"), axis=1)[:, ::side].copy()
                x = mx.array(rng.standard_normal((2, 3, n, d)), dtype=dtype)
                y = mx.array(rng.standard_normal((2, 3, n, m)), dtype=dtype)
                index = mx.array(indices[None, None])
                want = np.zeros(x.shape, "f")
                for j in range(m):
                    want[:, :, np.arange(n), indices[:, j]] += np.asarray(y[:, :, :, j], dtype="f")
                want = want.astype(np.asarray(x).dtype)

                def project(t, y=y, index=index):
                    return (gather(t, index) * y).sum()

                grad = mx.grad(project)
                for _ in range(3):
                    np.testing.assert_array_equal(np.asarray(grad(x)), want)
    finally:
        mx.set_default_device(old)
