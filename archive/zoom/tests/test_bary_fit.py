import numpy as np
import pytest

from src.bary_law import decode, project, system

mx = pytest.importorskip("mlx.core")


@pytest.fixture(autouse=True)
def cpu():
    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prior)


def batched_inputs(seed=14, d=32, sparse=False):
    from src.folio_fit import Rows

    rng = np.random.default_rng(seed)
    q, n, h = 63, 39, 4
    budget = [1, 5, 17, n]
    s = np.exp(rng.normal(size=(h, q, n)) * 1.2)
    if sparse:
        s[2, :, 0] = 0.0
        s[1, 0, :5] = 0.0
    p = s / s.sum(axis=-1, keepdims=True)
    full = rng.normal(size=(h, n, d))
    full[:, :, 0] = 1.0
    rel = rng.normal(size=p.shape)
    dp = p * (rel - (p * rel).sum(axis=-1, keepdims=True))
    j = np.stack([rng.permutation(n) for _ in budget])
    if sparse:
        j = np.broadcast_to(np.arange(n), j.shape)
    original = np.take_along_axis(full, j[:, :, None], axis=1)
    cols = np.take_along_axis(p, j[:, None, :], axis=2)
    deriv = np.take_along_axis(dp, j[:, None, :], axis=2)

    def arr(x):
        return mx.array(np.array(x, dtype="f"))

    rows = Rows(arr(cols), arr(p @ full), arr(deriv), arr(dp @ full))
    return (p, full, dp, j), (rows, arr(original), arr(full), budget)


@pytest.mark.parametrize("d", (1, 2, 7, 16, 128))
def test_parallel_projection(d):
    from src.bary_fit import project as solve

    rng = np.random.default_rng(42)
    a = rng.normal(size=(8, 20, d + 1)).astype("f")
    r = np.asarray(solve(mx.array(a)))
    np.testing.assert_allclose(r, np.stack([project(x) for x in a]), atol=2e-6)


@pytest.mark.parametrize("power", (0, 1, 2))
@pytest.mark.parametrize("steps", (1, 4, 16))
@pytest.mark.parametrize("derivative", (False, True))
@pytest.mark.parametrize("sparse", (False, True))
def test_batched_agreement(power, steps, derivative, sparse):
    from src.bary_fit import Rule, fit

    (p, v, dp, j), args = batched_inputs(sparse=sparse)
    n = args[-1]
    mass, value = [np.asarray(x) for x in fit(*args, Rule(power, steps, derivative))]
    for h, size in enumerate(n):
        idx = j[h, :size]
        prob = system(p[h], v[h], idx, power, dp[h] if derivative else None)
        log, msg = decode(prob.euler(steps), v[h])
        np.testing.assert_allclose(np.log(mass[h, :size, 0]), log, atol=5e-5, rtol=5e-5)
        np.testing.assert_allclose(value[h, :size], msg, atol=5e-5, rtol=5e-5)
        assert np.min(mass[h]) >= 1.0
        np.testing.assert_array_equal(mass[h, size:], np.ones_like(mass[h, size:]))
        assert (value[h] <= v[h].astype("f").max(axis=0)).all()
        assert (value[h] >= v[h].astype("f").min(axis=0)).all()
        assert (value[h, :, 0] == 1).all()


@pytest.mark.parametrize("dtype", ("bfloat16", "float32"))
@pytest.mark.parametrize("derivative", (False, True))
def test_bank_bounds(dtype, derivative):
    from src.bary_fit import Rule, heads
    from src.folio_cache import Bank
    from src.folio_data import KEEP_LEFT, KEEP_RIGHT

    rng = np.random.default_rng(28)
    k, v = (mx.array(rng.normal(size=(4, 83, 16)), dtype=getattr(mx, dtype)) for _ in range(2))
    q = mx.array(rng.normal(size=(4, 72, 16)), dtype=k.dtype)
    bank = Bank(83, k, v)
    selected = mx.array(np.stack([rng.permutation(59)[:43] for _ in range(4)]), dtype=mx.int32)
    sizes = [1, 5, 39, 43]
    entries = heads(bank, q, selected, sizes, Rule(1, 4, derivative), limit=16)
    for h, (e, n) in enumerate(zip(entries, sizes, strict=True)):
        assert e.key.shape == (n + KEEP_LEFT + KEEP_RIGHT, 16)
        assert bool(mx.array_equal(e.value[:KEEP_LEFT], v[h, :KEEP_LEFT]))
        assert bool(mx.array_equal(e.value[-KEEP_RIGHT:], v[h, -KEEP_RIGHT:]))
        keep = e.value[KEEP_LEFT:-KEEP_RIGHT]
        source = bank.interior()[1][h]
        assert bool(mx.all(keep >= source.min(axis=0)))
        assert bool(mx.all(keep <= source.max(axis=0)))
        assert bool(mx.all(mx.isfinite(e.weight)))
        assert bool(mx.all(e.weight >= 0))


def test_unobserved_columns_and_invalid_rules():
    from src.bary_fit import Rule, fit
    from src.folio_fit import Rows

    for changes in (dict(steps=-1), dict(power=3), dict(derivative="some")):
        with pytest.raises(ValueError):
            Rule(**changes)
    _, (rows, anchor, full, sizes) = batched_inputs()
    missing = Rows(mx.zeros_like(rows.p), rows.y)
    mass, val = fit(missing, anchor, full, sizes, Rule())
    np.testing.assert_allclose(np.asarray(val), np.asarray(anchor), atol=1e-6)
    assert bool(mx.all(mass == 1.0))
    with pytest.raises(ValueError):
        fit(missing, anchor, full, sizes, Rule(derivative=True))
    with pytest.raises(ValueError):
        fit(rows, anchor, full, [0, 3, 7, 8], Rule())
