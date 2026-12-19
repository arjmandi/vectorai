from dataclasses import replace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


@pytest.fixture(autouse=True)
def cpu():
    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prior)


def fake(n, prior, groups, weighted, dtype):
    from src.match_fit import Head
    from src.match_pack import pack

    rng = np.random.default_rng(128331)
    d = 32

    def x(*shape):
        return mx.array(rng.standard_normal(shape), dtype=dtype)

    lengths = [2, 4, 33, 17, 15, 2, 1, 21]
    source = [
        Head(x(k, d), x(k, d), x(k).astype(mx.float32) if weighted else mx.zeros((k,)))
        for k in lengths
    ]
    return (
        [pack(60, source, fee, weighted) for fee in (10, 0, 10**5)],
        (x(1, 8 * groups, n, d), x(1, 8, n + prior, d), x(1, 8, n + prior, d), d**-0.5),
    )


@pytest.mark.parametrize("a,prior", [(1, 0), (1, 3), (8, 0), (5, 7)])
@pytest.mark.parametrize("mult", [1, 4])
@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("dt", [mx.float32, mx.float16])
def test_oracle(a, prior, mult, weighted, dt):
    from src.match_drift import double, oracle
    from src.match_order import LAYOUTS, attention

    banks, args = fake(a, prior, mult, weighted, dt)
    ref = oracle(banks[0], *args, list(range(a)))
    for b in banks:
        y = oracle(b, *args, list(range(a)))
        np.testing.assert_array_equal(y, ref)
        for layout in LAYOUTS:
            z = double(attention(b, *args, layout))
            tol = 2e-6 if layout.wide or dt == mx.float32 else 0.003
            np.testing.assert_allclose(z[0], ref, atol=tol, rtol=tol)


def test_wrong_indices():
    from src.folio_cache import Bank
    from src.match_drift import audit, heads

    banks, _ = fake(1, 0, 1, True, mx.float32)
    source = Bank(60, mx.zeros((8, 60, 32)), mx.zeros((8, 60, 32)))
    assert len(audit(banks, source)) == 8
    ordered = banks[1]
    with pytest.raises(ValueError):
        heads(replace(ordered, order=None))
    with pytest.raises(ValueError):
        heads(replace(ordered, inverse=mx.zeros_like(ordered.inverse)))
    with pytest.raises(ValueError):
        audit(banks, replace(source, offset=62))
    with pytest.raises(ArithmeticError):
        b = banks[2]
        audit(
            [banks[0], replace(b, blocks=(replace(b.blocks[0], value=b.blocks[0].value + 1),))],
            source,
        )


def test_integer_summary():
    from src.match_drift import difference

    t = [[1.0, 1.0, 0.0, 0.0], [1, 0, 0, 4]]
    w = difference(t, [[1.0, 2.0, 0.0, 0.0], [1.5, 0.5, 0.5, 4.5]])
    assert w["n"] == w["unequal"] == 2 and w["changed"] == w["over"] == 1
    assert w["max_abs"] == 1 and w["max_centered"] == 0.75 and w["mean_kl"] > 0
    with pytest.raises(ValueError):
        difference([], t)


def test_trajectory():
    pytest.importorskip("mlx_lm.models.qwen3")
    from experiments.folio_validate import synthetic
    from src.folio_reader import prefill
    from src.match_drift import NAMES, audit, double, study
    from src.match_fit import Head
    from src.match_order import DEFAULT, read
    from src.match_pack import pack
    from src.match_pack import read as existing

    mx.random.seed(128)
    net = synthetic(64)
    tail = list(range(29))
    full = prefill(net, list(range(85)), 64)
    memories = {tag: [] for tag in NAMES}
    for b in full:
        arrays = [
            Head(b.key[i, :n], b.value[i, :n], mx.random.normal((n,)))
            for i, n in enumerate([8, 41])
        ]
        banks = [pack(b.offset, arrays, t) for t in (64, 0, 10**5)]
        assert len(audit(banks, b)) == 2
        for seq, mem in zip(memories.values(), banks, strict=True):
            seq.append(mem)
    active = memories[NAMES[0]]
    ref = double(existing(net, active, tail))
    assert np.array_equal(ref, double(read(net, active, tail, DEFAULT)))
    rows = study(net, memories, tail, ref)
    assert len(rows) == len(net.layers) * 12
    assert max(r["max_scaled"] for r in rows) < 1e-5
