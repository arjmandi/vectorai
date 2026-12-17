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


@pytest.mark.parametrize("lengths", [[1], [1, 1, 1], [2, 1, 7, 3], [7, 2, 4, 6, 9, 10, 7, 7]])
def test_allowed_positions(lengths):
    from src.vantage_reader import layout

    edges, mask = layout(5, lengths)
    expected = np.zeros((sum(lengths), 5 + sum(lengths)), bool)
    expected[:, :5] = True
    for i, size in zip(edges[:-1], lengths, strict=True):
        expected[i : i + size, 5 + i : 5 + i + size] = np.tri(size, dtype=bool)
    assert np.array_equal(expected, np.asarray(mask))
    for bad in ([], [0], [1] * 9):
        with pytest.raises(ValueError):
            layout(2, bad)


@pytest.mark.parametrize("quantized", [True, False])
@pytest.mark.parametrize("cut", [-1000.0, 0.3, 1000.0])
def test_full_execution(quantized, cut):
    from test_vantage import voter
    from test_velocity_live import small

    from src.folio_reader import prefill, restore
    from src.vantage_reader import compare, fixed, prepare, serial
    from src.vantage_vote import QUEUED, READERS
    from src.velocity_trace import arrays, trajectory

    net = small(quantized)
    rng = np.random.default_rng(1847)
    ids = list(range(29))
    tails = [rng.integers(128, size=t).tolist() for t in (8, 13, 16)]
    banks = {d: prepare(net, ids, d, 9) for d in (28, 36)}
    assert compare(banks[28], banks[36]) == 2 * 28 * 29 * 64
    compare(banks[28], prefill(net, ids, 9))
    store = restore(banks[36])
    m = voter(cut)
    qty = arrays([trajectory(net, banks[36], t) for t in tails])
    exp = m.replay(len(ids), list(map(len, tails)), qty)
    for k in READERS:
        seq = [serial(net, banks, store, t, k, m) for t in tails]
        assert np.array_equal(np.array(seq).T, np.stack(exp[k]))
    for k in QUEUED:
        b = banks[36 if k == "tile" else 28]
        direct = fixed(net, b, tails, k, m, packed=True)
        assert np.array_equal(exp[k][0], direct)
        # Replacing a complete sibling leaves the other computations alone.
        original = tails[0]
        tails[0] = [76] * len(original)
        again = fixed(net, b, tails, k, m, packed=True)
        tails[0] = original
        assert np.array_equal(direct[1:], again[1:])
    bad = [*banks[28]]
    bad[7] = bad[8]
    with pytest.raises(ValueError):
        compare(bad, banks[36])


@pytest.mark.parametrize("j", range(3))
def test_logits_isolation(j):
    from test_velocity_live import small

    from src.folio_mask import causal
    from src.folio_reader import tokens
    from src.vantage_reader import layout, packed_block, prepare

    net = small(True)
    bank = prepare(net, list(range(11)), 28, 6)[0]
    tails = [[1, 2, 3], [4, 5, 6, 7, 8], [12, 14]]
    n = len(tails[j])
    edges, mask = layout(11, list(map(len, tails)))
    layer = net.layers[0]
    h = net.model.embed_tokens(tokens(sum(tails, [])))
    y = packed_block(layer, bank, h, edges, mask)
    u = net.model.embed_tokens(tokens(tails[j]))
    v = layer(u, causal(11, n), bank)
    assert np.allclose(np.asarray(y[:, edges[j] : edges[j + 1]]), np.asarray(v), atol=2e-6)
