import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm.models.qwen3")


@pytest.fixture(autouse=True)
def cpu():
    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prior)


def test_packed_position_offsets():
    from test_velocity_live import small

    from src.elm_reader import angles, index, phase, rotate

    a = small(False).layers[0].self_attn
    x = mx.random.normal((1, 2, 17, 64))
    take = [0, 3, 7, 14, 16]
    expected = mx.take(a.rope(x, offset=2741), index(take), axis=2)
    twist = phase(angles(a, 2741, 17), index(take) + 2741, 2741)
    result = rotate(mx.take(x, index(take), axis=2), twist)
    np.testing.assert_allclose(np.asarray(expected), np.asarray(result), atol=2e-6)


@pytest.mark.parametrize("freeze", [False, True])
def test_sparse_layout(freeze):
    from src.elm_reader import sparse

    plan = sparse(4, [8, 5], [[3, 5, 7], [0, 2, 4]], freeze)
    np.testing.assert_array_equal(np.asarray(plan.active), [3, 5, 7, 8, 10, 12])
    np.testing.assert_array_equal(np.asarray(plan.queries), [7, 9, 11, 4, 6, 8])
    allowed = np.zeros((6, 13 if freeze else 6), bool)
    for i, k in enumerate([3, 5, 7, 0, 2, 4]):
        lo = (8 if freeze else 3) if i >= 3 else 0
        end = lo + (k + 1 if freeze else i % 3 + 1)
        allowed[i, lo:end] = True
    assert np.asarray(plan.mask)[:, :4].all()
    np.testing.assert_array_equal(np.asarray(plan.mask)[:, 4:], allowed)
    if freeze:
        idx = np.asarray(plan.mapping)
        assert np.array_equal(idx, [0, 1, 2, 13, 4, 14, 6, 15, 16, 9, 17, 11, 18])
    for bad in ([2, 3], [-1, 4], [4, 2, 4], [1, 1, 4], []):
        with pytest.raises(ValueError):
            sparse(4, [5], [bad], freeze)


@pytest.mark.parametrize("a,b", [(2, 1), (4, 2), (4, 4)])
def test_log_mass_derivative_matches_repeated_attention(a, b):
    from scipy.special import softmax

    from src.elm_reader import index, statistics
    from src.vantage_reader import layout

    rng = np.random.default_rng(934)
    q = rng.normal(size=(1, a, 23, 4))
    k, v = rng.normal(size=(2, 1, b, 37, 4))
    _, mask = layout(14, [11, 12])
    ix = list(range(3, 11)) + list(range(15, 23))
    attn, diff = statistics(*map(mx.array, (q, k, v)), mask, index(ix), 0.5, 14, True)
    val = v[0].repeat(a // b, axis=0)
    z = (q[0][:, ix] @ k[0].repeat(a // b, axis=0).swapaxes(-1, -2)) * 0.5
    z = np.where(np.asarray(mask)[ix][None], z, -np.inf)
    mass = softmax(z, axis=-1).sum((0, 1))[14:]
    np.testing.assert_allclose(np.asarray(attn), mass, rtol=2e-6)
    exact = []
    for j in range(14, 37):
        small = (np.arange(37) == j) * 1e-5
        derivative = ((softmax(z + small, -1) - softmax(z - small, -1)) @ val) / (2e-5)
        exact.append(np.sum(derivative**2))
    np.testing.assert_allclose(np.asarray(diff), exact, rtol=2e-5, atol=1e-7)


@pytest.mark.parametrize("quantized", [True, False])
def test_sparse_first_frozen_block_and_repeated_full(quantized):
    from test_velocity_live import small

    from src.elm_reader import rotations, shorten, sparse
    from src.vantage_reader import layout, packed_block, prepare

    net = small(quantized)
    banks = prepare(net, list(range(19)), 28, 9)
    lens = [12, 13, 14]
    edges, mask = layout(19, lens)
    h = mx.random.normal((1, sum(lens), 64))
    for freeze, preserve in ((False, True), (True, True), (True, False)):
        plan = sparse(
            19, lens, [list(range(n)) if preserve else [0, 5, n - 1] for n in lens], freeze
        )
        full = h
        chosen = mx.take(h, plan.active, axis=1)
        for i in range(3 if preserve else 1):
            layer, bank = net.layers[i], banks[i]
            full = packed_block(layer, bank, full, edges, mask)
            spins = rotations(layer.self_attn, bank.length, max(lens), plan)
            chosen = shorten(layer, bank, chosen, plan, h if freeze else None, spins)
            np.testing.assert_allclose(
                np.asarray(chosen),
                np.asarray(mx.take(full, plan.active, axis=1)),
                rtol=1e-5,
                atol=2e-5,
            )


@pytest.mark.parametrize("stop", [8, 15, 24])
def test_screen_matches_separate_services(stop):
    from test_elm import template
    from test_vantage import voter
    from test_velocity_live import small

    from src.elm import BASES, RANK, Branch
    from src.elm_reader import mixed, service
    from src.vantage_reader import prepare

    net = small(True)
    votes = voter()
    banks = prepare(net, list(range(15)), 28, 9)
    # The small model has only 128 rows, so use made-up in-vocabulary tokens.
    ts = [list(range(len(template(p)))) for p in (1, 9, 3)]
    rules = [
        Branch(r, stop, 12, mode) for r in RANK if r != "structure" for mode in ("freeze", "omit")
    ]
    saved = dict(mixed(net, banks, ts, votes, rules))
    assert len(saved) == len(rules) + 1
    for name, (ans, positions, z) in saved.items():
        a, p, s = service(net, banks, ts, votes, name)
        assert p == positions and np.array_equal(a, ans)
        if s is not None:
            np.testing.assert_array_equal(s, z)
        changed = [ts[0], [6] * len(ts[1]), ts[2]]
        c, q, sc = service(net, banks, changed, votes, name)
        np.testing.assert_array_equal(c[::2], a[::2])
        if sc is not None:
            np.testing.assert_array_equal(sc[::2], z[::2])
            assert q[::2] == p[::2]
    for name in BASES:
        if name in ("vote20", "vote24"):
            res = service(net, banks[: int(name[-2:])], ts, votes, name)
            assert res[0].shape == (3,) and res[2].shape == (3, 7, 4)
