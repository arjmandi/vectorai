from importlib.util import find_spec

import numpy as np
import pytest


@pytest.mark.skipif(find_spec("mlx") is None, reason="Apple or MLX runtime")
@pytest.mark.parametrize("seed", range(19))
def test_low_rank(seed):
    import mlx.core as mx

    from src.fast_field import polynomial

    rng = np.random.default_rng(seed)
    n, m = 13 + seed, 4 + seed % 9
    x = rng.uniform(-1, 1, (2, n, 4))
    w = rng.lognormal(size=(2, n, m))
    c = w / w.sum(2, keepdims=True)
    d = (w / w.sum(1, keepdims=True)).transpose(0, 2, 1)
    with mx.stream(mx.cpu):
        args = [mx.array(z.astype("f")) for z in (c, d, x)]
        for alpha in (0.0, 0.2, 0.75, 0.9):
            ref = c @ np.linalg.solve(np.eye(m) - alpha * (d @ c), (1 - alpha) * (d @ x))
            for s in (0, 1, 3, 6):
                val = np.array(polynomial(*args, alpha=alpha, levels=s))
                err = abs(ref - val).max()
                assert err <= alpha ** (2**s) * abs(x).max() + 1.0e-6
        with pytest.raises(ValueError):
            polynomial(*args, alpha=1.0)
