import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


@pytest.fixture(autouse=True)
def cpu():
    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prior)


@pytest.mark.parametrize("kind", ["response", "mass", "value", "slope", "pair"])
def test_reference(kind):
    from experiments.folio_audit import certify, check

    certify(check(1, kind))


@pytest.mark.parametrize("kind", ["trail", "stride", "keydiff", "peak"])
def test_material_kept_once(kind):
    from experiments.folio_audit import instance
    from src.folio_fit import Fit, addresses, rankings, synthesize

    q, k, v, m = instance(3)
    x, y, z = map(mx.array, (q, k, v))
    o = rankings(kind, y, x) if kind in ["keydiff", "peak"] else None
    j = addresses(kind, y, m, o)
    a, b, w = synthesize(x, y, z, j, Fit("raw"))
    assert w is None
    ids = np.array(j).astype(int)
    assert np.all(np.diff(ids, axis=1) > 0)
    if kind == "trail":
        assert np.all(ids == np.arange(k.shape[1] - m, k.shape[1]))
    if kind == "stride":
        assert np.all(ids == np.array([(i + 0.5) * k.shape[1] / m for i in range(m)], int))
    if kind == "keydiff":
        u = k.astype(float) / np.linalg.norm(k.astype(float), axis=2, keepdims=True)
        s = u @ u.transpose(0, 2, 1)
        ref = np.sort(np.argsort(s.sum(2), axis=1)[:, :m], axis=1)
        np.testing.assert_array_equal(ids, ref)
    np.testing.assert_array_equal(np.array(a), np.take_along_axis(k, ids[:, :, None], axis=1))
    np.testing.assert_array_equal(np.array(b), np.take_along_axis(v, ids[:, :, None], axis=1))


@pytest.mark.parametrize("kind", ["response", "mass", "value", "slope", "pair", "raw"])
def test_full_capacity_recovers_everything(kind):
    from experiments.folio_audit import instance
    from src.folio_fit import Fit, addresses, synthesize

    q, k, v, _ = instance(0)
    x, y, z = map(mx.array, (q, k, v))
    j = addresses("stride", y, k.shape[1])
    a, b, c = synthesize(x, y, z, j, Fit(kind), 11)
    np.testing.assert_array_equal(np.array(a), k)
    np.testing.assert_allclose(np.array(b), v, atol=2.0e-4)
    if c is not None:
        assert np.abs(np.array(c)).max() < 1.0e-4


@pytest.mark.parametrize("kind", ["response", "mass", "value", "slope", "pair"])
def test_tile_size_is_only_implementation(kind):
    from experiments.folio_audit import instance
    from src.folio_fit import Fit, addresses, synthesize

    q, k, v, m = instance(1)
    x, y, z = map(mx.array, (q, k, v))
    j = addresses("stride", y, m)
    first = synthesize(x, y, z, j, Fit(kind), 1000)
    second = synthesize(x, y, z, j, Fit(kind), 7)
    for a, b in zip(first, second, strict=True):
        np.testing.assert_allclose(np.array(a), np.array(b), atol=4.0e-5)


@pytest.mark.parametrize(
    "field,value",
    [
        ("low", 0),
        ("high", np.inf),
        ("high", 0.5),
        ("ridge", -1),
        ("ridge", 0),
        ("step", 0),
        ("iterations", 0),
        ("method", "other"),
    ],
)
def test_bad_options(field, value):
    from src.folio_fit import Fit

    with pytest.raises(ValueError):
        Fit(**{field: value})
