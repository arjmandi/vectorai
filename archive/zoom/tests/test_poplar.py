import numpy as np
import pytest

from src.aspen import WIDTH, multiply
from src.pine import visible
from src.poplar import EXTRA, MENU, PRIMARY, RATES, cuts, fees, inputs, layout
from src.rowan import Input


def group(seed):
    rng = np.random.default_rng(seed)
    q = [rng.integers(10, 1000, int(z)) for z in rng.integers(1, 48, 5)]
    pages = [rng.integers(110, 9000, int(z)) for z in rng.integers(1, 70, 5)]
    pages[-1] = rng.integers(113, 2000, 380)
    pack = Input.make(list(zip(q, pages, strict=True)))
    valid = visible(pack.length)
    v = rng.random((*valid.shape, 5)) * valid[:, :, None]
    return pack, v / v.sum(1, keepdims=True)


@pytest.mark.parametrize("seed", range(16))
@pytest.mark.parametrize("method", ["heat", *EXTRA])
def test_bill(seed, method):
    pack, v = group(seed)
    path = layout(pack, v, method, RATES[seed % 6])
    ref = path.bill()
    for mode in ("first", "seventh", "omit", "both"):
        arrs, last = inputs(pack, path, mode, method)
        initial, half = cuts(mode, method)
        assert last == half and (arrs[-1] is not None) == initial
        bill = fees(pack, path, mode, method)
        assert np.array_equal(bill["layers"], ref["token_layers"])
        for j, (n, a, b) in enumerate(zip(pack.bill, ref["first"], ref["last"], strict=True)):
            x = [a] * 6 + [b] * 6
            k = x.copy()
            if initial:
                k[0] = n
            if half:
                k[6] = a
            all_keys = sum(k)
            att = sum(q * t for q, t in zip(x, k, strict=True))
            assert bill["extra"][j] == all_keys - sum(x)
            assert bill["pairs"][j] == att
            assert bill["mac"][j] == multiply(sum(x), att, b) + 2 * WIDTH**2 * (all_keys - sum(x))
            assert bill["full"][j] == multiply(12 * n, 12 * n * n, n)
        assert (bill["mac"] <= bill["padded_mac"]).all()
        assert (bill["mac"] <= bill["full"]).all()
        assert (bill["pairs"] >= ref["attention_pairs"]).all()
        if mode == "both":
            assert np.array_equal(bill["extra"], pack.bill - ref["last"])


def test_settings():
    pack, v = group(0)
    assert len(set(MENU)) == len(MENU) == 37 and PRIMARY[1:] in MENU
    path = layout(pack, v, "full", 1.0)
    assert np.array_equal(path.keep, pack.doc)
    for mode in ("omit", "both", "first", "seventh"):
        f = fees(pack, path, mode, "full")
        assert np.array_equal(f["mac"], f["full"])
    with pytest.raises(ValueError):
        cuts("other", "uniform")
    with pytest.raises(ValueError):
        layout(pack, v, "full", 0.25)


@pytest.mark.parametrize("block", [0, 6])
def test_one_step(block):
    mx = pytest.importorskip("mlx.core")
    from src.net import Net
    from src.poplar_device import send
    from src.split import layers

    rng = np.random.default_rng(7441)
    net = Net.__new__(Net)
    net.h, net.d, net.eps = 12, 32, 1.0e-5
    net.w = {}
    prefix = f"encoder.layer.{block}."
    for name, p, q in (
        ("attention.self.qkv", 384, 1152),
        ("attention.output.dense", 384, 384),
        ("output.dense", 1536, 384),
        ("intermediate.dense", 384, 1536),
    ):
        net.w[prefix + name + ".weight"] = mx.array(rng.normal(0, p**-0.5, (q, p)).astype("f"))
        net.w[prefix + name + ".bias"] = mx.array(rng.normal(0, 0.1, q).astype("f"))
    for name in ("output.LayerNorm", "attention.output.LayerNorm"):
        net.w[prefix + name + ".weight"] = mx.ones((384,))
        net.w[prefix + name + ".bias"] = mx.zeros((384,))
    ids = mx.array(rng.normal(size=(3, 20, 384)).astype("f"))
    live = mx.arange(20)[None, :] < mx.array([[19], [13], [16]])
    index = mx.array([[0, 2, 17, 18], [0, 2, 4, 9], [0, 3, 7, 9]])
    control = mx.take_along_axis(
        layers(net, ids, live, block, block + 1), index[:, :, None], axis=1
    )
    short = send(net, ids, live, index, block)
    np.testing.assert_allclose(np.asarray(short), np.asarray(control), rtol=1.0e-4, atol=1.0e-5)
    no = layers(
        net,
        mx.take_along_axis(ids, index[:, :, None], axis=1),
        mx.ones((3, 4), mx.bool_),
        block,
        block + 1,
    )
    assert np.mean(np.abs(np.asarray(short) - np.asarray(no))) > 0.02


@pytest.mark.parametrize("seed", range(16))
def test_unchanged_rules(seed):
    from src.pine import FRACTIONS, predict
    from src.poplar import choose_count

    pack, v = group(seed)
    for method in ("heat", *EXTRA):
        for rate in FRACTIONS:
            count = np.ceil(pack.length * rate).astype(int)
            np.testing.assert_array_equal(
                choose_count(v, pack.length, method, count), predict(v, pack.length, method, rate)
            )
