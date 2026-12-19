"""Every transfer baseline must accept a fresh group, including the raw 28-layer reader."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm.models.qwen3")


@pytest.mark.parametrize("quantized", [True, False])
def test_all_packed(quantized):
    from test_vantage import voter
    from test_velocity_live import small

    from src.elm import BASES, reached
    from src.elm_reader import prefix, service
    from src.vantage_reader import prepare

    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        net = small(quantized)
        votes = voter()
        banks = prepare(net, list(range(22)), 36, 9)
        ts = [list(range(n)) for n in (18, 30, 8)]
        _, _, small_scores, _ = prefix(net, banks[:28], ts, [], 28)
        gold = np.asarray(small_scores[-1]).argmax(1)
        for k in BASES:
            z, where, _ = service(net, banks[: reached(k)], ts, votes, k)
            assert where is None and z.shape == (3,)
            if k == "raw28":
                np.testing.assert_array_equal(z, gold)
            alt = service(net, banks[: reached(k)], [ts[0], [5] * 30, ts[2]], votes, k)
            np.testing.assert_array_equal(alt[0][::2], z[::2])
    finally:
        mx.set_default_device(prior)
