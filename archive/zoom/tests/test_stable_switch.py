from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


@pytest.fixture(autouse=True)
def cpu():
    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prior)


def dummy():
    return SimpleNamespace(
        decode=lambda ids: "".join(chr(65 + n % 26) for n in ids),
        eos_token_id=1000,
        get_vocab=lambda: {},
        chat_template=None,
        clean_up_tokenization_spaces=False,
    )


def model(quant):
    pytest.importorskip("mlx_lm")
    import mlx.nn as nn

    from experiments.folio_validate import synthetic

    mx.random.seed(7831)
    net = synthetic(128)
    if quant:
        nn.quantize(net, group_size=64, bits=4)
    return net


@pytest.mark.parametrize("quant", (False, True))
def test_switches(quant):
    from experiments.stable_tail import compare_branches
    from src.stable_read import Request, compare, serve
    from src.stable_switch import AXES, SUBSETS, dispatch, groups, scan

    net = model(quant)
    prompt = tuple(range(120))
    tok = dummy()
    r = Request(0, (67, 114, 120), "explicit")
    _, baseline = serve(net, tok, None, prompt, r, limit=3, detail=True)
    for group in SUBSETS:
        kind, lookup = groups(net)
        old = kind.__call__
        with dispatch(net, group) as changed:
            _, out = serve(net, tok, None, prompt, r, detail=True, limit=3)
        assert old is kind.__call__
        assert len(lookup) == 3 * 7
        assert set(changed) == set(group)
        assert changed.get("mix", 0) == 3 * int("mix" in group)
        assert all(g in AXES for g in changed)
        if not group:
            assert not compare(out, baseline)["discrepancy"]
        summary, levels = compare_branches("a", "b", baseline, out, 6, changed)
        assert len(levels) == 3
        assert all(r["key_before_six"] == r["value_before_six"] == 0 for r in levels)
        assert summary["key"] == sum(z["key"] for z in levels)
    panel = list(scan(net, prompt))
    assert len(panel) == 25
    # CPU RMS normalization may change its reduction at a row-block boundary.
    # Check every reported bit count, and compare the underlying numbers too.
    from src.stable_switch import projections

    ref = projections(net, prompt[-64:], len(prompt) - 64)["norm"]
    for row in panel:
        n = row["size"]
        bits = projections(net, prompt[-n:], len(prompt) - n)["norm"]
        assert row["norm"] == np.count_nonzero(bits != ref[-n:])
        assert ref.dtype == np.uint32
        np.testing.assert_allclose(bits.view("f"), ref[-n:].view("f"), atol=2e-6, rtol=2e-6)
    assert panel[-1]["size"] == 64
    assert not sum(v for k, v in panel[-1].items() if k != "size")


@pytest.mark.parametrize("length", (1, 2, 6, 8, 9, 10, 12))
def test_only_independent_queries(length):
    from src.folio_mask import causal
    from src.stable_switch import extend, visibility

    rng = np.random.default_rng(763)
    x = mx.array(rng.normal(size=(1, 3, length, 16)), dtype=mx.float32)
    k, v = [mx.array(rng.normal(size=(1, 3, 121, 16)), dtype=mx.float32) for _ in range(2)]
    mask = visibility(121, length, 16)
    if length > 1:
        assert bool(mx.array_equal(mask[:length], causal(121 - length, length)))
    y = extend(x, 16)
    assert bool(mx.array_equal(x, y[:, :, :length]))
    assert bool(mx.all(y[:, :, length:] == 0.0))

    def run(q, m):
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=0.25, mask=m)

    a = run(x, mask[:length])
    b = run(y, mask)
    np.testing.assert_allclose(np.asarray(a), np.asarray(b[:, :, :length]), atol=1e-5)


def test_branch():
    from src.stable_read import Request, compare, serve
    from src.stable_switch import dispatch

    net = model(True)
    prompt = tuple(range(156))
    tok = dummy()
    cache, _ = serve(net, tok, None, prompt[:-64], Request(0, (48, 92), "explicit"), generate=False)
    r = Request(92, (150, 156), "explicit")
    with dispatch(net, ("input", "mix")):
        _, out = serve(net, tok, cache, prompt, r, limit=3, copy=True)
    assert cache[0].offset == 92
    with dispatch(net, ("input", "mix")):
        _, expected = serve(
            net, tok, None, prompt, Request(0, (48, 92, 150, 156), "explicit"), limit=3
        )
    assert not compare(out, expected)["discrepancy"]


def test_rejections():
    from src.stable_switch import dispatch, extend

    net = model(False)
    with pytest.raises(ValueError):
        with dispatch(net, ("invalid",)):
            pass
    with pytest.raises(ArithmeticError):
        with dispatch(net, ("mix",)):
            pass
    with pytest.raises(ValueError):
        extend(mx.ones((1, 5, 4)), 5)
