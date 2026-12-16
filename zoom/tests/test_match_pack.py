import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


@pytest.fixture(autouse=True)
def cpu():
    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prior)


def head_data(sizes, mult, a, b, weighted=True):
    from src.match_fit import Head

    d = 32
    rng = np.random.default_rng(411)

    def x(*shape):
        return mx.array(rng.standard_normal(shape), dtype=mx.float32)

    heads = [Head(x(n, d), x(n, d), x(n) if weighted else mx.zeros((n,))) for n in sizes]
    return (
        heads,
        x(1, len(sizes) * mult, a, d),
        x(1, len(sizes), a + b, d),
        x(1, len(sizes), a + b, d),
    )


def numpy_eval(heads, q, k, v):
    q, k, v = [np.asarray(z).astype("d") for z in [q, k, v]]
    a = q.shape[2]
    b = k.shape[2] - a
    y = np.zeros_like(q)
    for h in range(q.shape[1]):
        j = h // (q.shape[1] // len(heads))
        z = heads[j]
        for i in range(a):
            pos = b + i + 1
            keys = np.vstack((np.asarray(z.key), k[0, j, :pos]))
            vals = np.vstack((np.asarray(z.value), v[0, j, :pos]))
            beta = np.r_[np.asarray(z.weight), np.zeros(pos)]
            scores = q[0, h, i] @ keys.T / np.sqrt(q.shape[3]) + beta
            p = np.exp(scores - scores.max())
            y[0, h, i] = (p / p.sum()) @ vals
    return y


@pytest.mark.parametrize("a,b", [(11, 0), (6, 3), (1, 23), (1, 0)])
@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("mult", [1, 4])
def test_against_unpadded(a, b, weighted, mult):
    from src.match_pack import mix, pack

    lengths = [15, 4, 36, 14, 4, 29, 44, 3]
    heads, q, k, v = head_data(lengths, mult, a, b, weighted)
    ref = numpy_eval(heads, q, k, v)
    for price in (0, 15, 1000):
        m = pack(62, heads, price, weighted)
        m.verify()
        assert m.useful == sum(lengths) <= m.slots
        if price == 0:
            assert m.slots == m.useful
        if price == 1000:
            assert m.slots == 8 * max(lengths) and m.order is None
        actual = mix(m, q, k, v, q.shape[-1] ** -0.5)
        np.testing.assert_allclose(np.asarray(actual), ref, atol=2e-6)


@pytest.mark.parametrize("weighted", [True, False])
def test_match_reader(weighted):
    pytest.importorskip("mlx_lm.models.qwen3")
    from experiments.folio_validate import synthetic
    from src.folio_reader import read as uniform
    from src.match_fit import Head
    from src.match_pack import pack, read
    from src.spine_read import Exit
    from src.spine_read import read as partial
    from src.spine_state import fit, record

    mx.random.seed(983)
    model = synthetic(64)
    prefix = list(range(82))
    suffix = list(range(44))
    full, states = record(model, prefix, 31)
    banks = []
    uneven = []
    for base in full:
        k, v = base.interior()
        bias = mx.random.normal(k.shape[:2]) if weighted else mx.zeros(k.shape[:2])
        b = base.replace(k, v, bias)
        banks.append(b)
        heads = [Head(b.key[h], b.value[h], b.bias[h]) for h in range(2)]
        uneven.append(pack(b.offset, heads, 0, weighted))
    np.testing.assert_allclose(
        np.asarray(read(model, uneven, suffix)),
        np.asarray(uniform(model, banks, suffix)),
        atol=3e-5,
    )
    for mode in ("copy", "slope", "state", "omit", "early"):
        route = Exit(1, mode)
        path = fit(states, 1, 1, mode) if route.learned else None
        pred = read(model, uneven, suffix, route, path)
        ref = partial(model, banks, suffix, route, path)
        np.testing.assert_allclose(np.asarray(pred), np.asarray(ref), atol=3e-5)


def test_invalid_padding():
    from dataclasses import replace

    from src.match_pack import pack

    heads, _, _, _ = head_data([7, 3, 6], 1, 3, 0)
    m = pack(12, heads, 1000)
    b = m.blocks[0]
    with pytest.raises(ArithmeticError):
        replace(m, blocks=(replace(b, bias=mx.zeros_like(b.bias)),)).verify()
    with pytest.raises(ValueError):
        replace(m, groups=((2, 2, 0),)).verify()
