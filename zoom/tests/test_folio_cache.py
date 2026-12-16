import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


@pytest.fixture(autouse=True)
def cpu():
    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prior)


def bank(dtype=mx.float32):
    from src.folio_cache import Bank

    rng = np.random.default_rng(21675)
    return Bank(
        72, *(mx.array(rng.standard_normal((3, 72, 128)).astype("f"), dtype) for _ in range(2))
    )


def test_packed_size_and_error():
    from src.folio_cache import low_precision, validate

    b = bank(mx.float16)
    q = list(low_precision([b]))[0]
    validate([q])
    assert b.size == 3 * 72 * 128 * 4 and q.size == 3 * 72 * 2 * (64 + 8)
    for a, c, (code, scale, bias) in zip(b.arrays(), q.unpack(), [q.key, q.value], strict=True):
        assert c.dtype == a.dtype
        z = np.array(a).astype(float).reshape(-1, 64)
        actual = np.array(c).reshape(-1, 64)
        # Affine group quantization can clip either endpoint. Decode nibbles
        # independently, then check against the nearest representable level.
        nibbles = (np.array(code)[..., None] >> np.arange(0, 32, 4, dtype=np.uint32)) & 15
        step = np.array(scale).astype(float).reshape(-1, 1)
        off = np.array(bias).astype(float).reshape(-1, 1)
        explicit = nibbles.reshape(-1, 64) * step + off
        nearest = np.clip(np.round((z - off) / step), 0, 15) * step + off
        np.testing.assert_allclose(actual, explicit, atol=0.004)
        assert np.all(np.abs(explicit - z) <= np.abs(nearest - z) + 0.008)
        assert np.linalg.norm(actual - z) / np.linalg.norm(z) < 0.1
    with pytest.raises(ValueError):
        q.quantize()


@pytest.mark.parametrize("kind", ["response", "slope", "pair", "raw"])
def test_mask_size_and_boundaries(kind):
    from src.folio_cache import compact, prioritize, validate
    from src.folio_fit import Fit

    b = bank()
    q = mx.array(np.random.default_rng(133).standard_normal((3, 120, 128)).astype("f"))
    order = list(prioritize([b], "peak", [q]))
    compressed = list(compact([b], "peak", 18, Fit(kind), order, [q]))[0]
    validate([compressed])
    assert compressed.offset == 72 and compressed.length == 42
    assert compressed.size == 42 * 3 * (128 * 8 + 4 * (kind != "raw"))
    for v, z in zip(b.arrays(), compressed.arrays()[:2], strict=True):
        for sl in [slice(16), slice(-8, None)]:
            np.testing.assert_array_equal(np.array(v[:, sl]), np.array(z[:, sl]))
    if kind == "raw":
        mask = np.array(compressed.mask(13, 2))
        np.testing.assert_array_equal(mask, np.arange(55)[None, :] <= 42 + np.arange(13)[:, None])
        assert compressed.mask(1, 2) is None
        return
    bias = np.array(compressed.bias)
    assert np.all(bias[:, :16] == 0.0) and np.all(bias[:, -8:] == 0.0)
    for t in (1, 2, 17):
        mask = np.array(compressed.mask(t, 4))
        expected = np.full((1, 12, t, 42 + t), -np.inf)
        expected[:, :, :, :42] = np.repeat(bias, 4, 0)[None, :, None, :]
        for i in range(t):
            expected[:, :, i, 42 : 43 + i] = 0.0
        np.testing.assert_array_equal(mask, expected)


def test_immutable():
    from src.folio_cache import compact

    b = next(compact([bank()], "stride", 5))
    old = [np.array(x).copy() for x in b.arrays()]
    for size in (1, 47, 3):
        q = mx.ones((1, 3, size, 128))
        x, y = b.update_and_fetch(q, -q)
        assert x.shape == (1, 3, 29 + size, 128)
        for actual, origin, target in [(x, old[0], 1), (y, old[1], -1)]:
            np.testing.assert_array_equal(np.array(actual)[0, :, :29], origin)
            assert np.all(np.array(actual)[0, :, 29:] == target)
        assert b.offset == 72 and b.length == 29
    for a, c in zip(old, b.arrays(), strict=True):
        np.testing.assert_array_equal(a, np.array(c))


def test_defend_inputs():
    from src.folio_cache import Bank, compact, validate

    b = bank()
    with pytest.raises(ValueError):
        validate([b, *compact([b], "trail", 15)])
    with pytest.raises(ValueError):
        Bank(65, *b.arrays())
    with pytest.raises(ValueError):
        Bank(72, *b.arrays(), mx.ones((2, 72)))
    with pytest.raises(ArithmeticError):
        validate([Bank(72, b.key * mx.inf, b.value)])
    with pytest.raises(ValueError):
        list(compact([b], "trail", 49))
