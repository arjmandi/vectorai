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


@pytest.mark.parametrize("name", ["existing", "uniform", "planned", "flexible"])
@pytest.mark.parametrize("copy", [False, True])
def test_constant(name, copy):
    pytest.importorskip("mlx_lm")
    from experiments.folio_validate import synthetic
    from src.stable_read import compare, first_change, plan, serve

    mx.random.seed(318)
    net = synthetic(128)
    start = tuple(np.arange(212).tolist())
    seqs = [(*start, 0, 2, 4), (*start, 1, 7, 9, 0)]
    orig = type(net).__call__
    first, second = plan(seqs, name, False)
    tok = dummy()
    cache, _ = serve(net, tok, None, seqs[0], first, limit=2, capture=False)
    _, reply = serve(net, tok, cache, seqs[1], second, copy=copy, detail=True, limit=3)
    _, cold = serve(net, tok, None, seqs[1], plan(seqs, name, True)[1], detail=True, limit=3)
    _, warm = serve(net, tok, None, seqs[1], plan(seqs, name, True)[1], generate=False)
    assert len(cold.ids) == len(cold.scores) == 3 and type(net).__call__ is orig
    assert cold.stats["tokens"] == len(seqs[1]) and warm.stats["generated"] == 0
    assert compare(cold, warm)["logits"] == 0
    if name != "existing":
        assert not compare(cold, reply)["discrepancy"]
        assert first_change(cold, reply)["common"] == 3
    assert len(reply.ids) == 3 and reply.stats["blocks"] == len(second.ends)


@pytest.mark.parametrize("dt", [mx.bfloat16, mx.float32, mx.float16])
def test_bits(dt):
    from src.stable_read import bits, counts

    x = mx.array([0.0, -0.0, 0.125], dtype=dt)
    a = bits(x)
    assert a.dtype.itemsize == x.itemsize
    x[1] = 0.0
    assert counts(bits(x), a) == 1


def test_endpoint_rules():
    from src.stable_read import Request, mask, plan

    assert mask("auto", 96, 63) is None
    assert mask("auto", 97, 63) is not None
    with pytest.raises(ArithmeticError):
        mask("safe", 97, 63)
    with pytest.raises(ValueError):
        Request(1, (14,), "safe")
    with pytest.raises(ValueError):
        Request(0, (521,), "explicit")
    with pytest.raises(ValueError):
        plan(["abc"], "raw", True)


def test_partial_cut():
    from src.stable_read import first_change

    a = SimpleNamespace(ids=(3, 0, 4), scores=[None, np.array([2.0, 1.0, 0.0]), None])
    b = SimpleNamespace(ids=(3, 2), scores=[None, np.array([1.0, 0.0, 1.0])])
    w = first_change(a, b)
    assert w["first_gap"] == 1 and w["common"] == 1
    assert w["second_gap"] == 0 and w["preference_a"] == 2
    b.ids = (3, 0)
    with pytest.raises(ArithmeticError):
        first_change(a, b)


def test_case_layouts():
    pytest.importorskip("mlx_lm")
    from experiments.stable_case import designs
    from src.stable_read import Request

    seqs = [tuple([0] * k + [1] * 43) for k in (428, 780, 1499, 2192)]
    grid = {tag: p for tag, p, _, _, _ in designs(seqs)}
    assert len(grid) == 15
    assert grid["cold"][:3] == (
        Request(0, (471,), "auto"),
        Request(0, (512, 823), "auto"),
        Request(0, (512, 1024, 1536, 1542), "auto"),
    )
    assert grid["cached"][:3] == (
        Request(0, (471,), "auto"),
        Request(428, (823,), "auto"),
        Request(780, (1292, 1542), "auto"),
    )
    assert grid["boundaries_auto"][0].ends == (428, 780, 1292, 1542)
    assert grid["uniform"][2].keep == 512
    assert grid["uniform_copy"] == grid["uniform"]


def test_multiple_prefill_calls():
    pytest.importorskip("mlx_lm")
    from experiments.folio_validate import synthetic
    from src.stable_read import Request, compare, serve

    mx.random.seed(883)
    net = synthetic(128)
    prompt = tuple(list(range(256)) * 2 + [71, 85, 91])
    tok = dummy()
    _, auto = serve(net, tok, None, prompt, Request(0, (512, 515), "auto"), detail=True, limit=1)
    _, safe = serve(net, tok, None, prompt, Request(0, (512, 515), "safe"), detail=True, limit=1)
    assert not compare(auto, safe)["discrepancy"]
    assert auto.stats["blocks"] == 2


def test_forced_auto_boundaries():
    """A forced cut may lie inside the generator's nominal first block."""
    pytest.importorskip("mlx_lm")
    from experiments.folio_validate import synthetic
    from src.stable_read import Request, compare, serve

    mx.random.seed(883)
    net = synthetic(128)
    prompt = tuple(list(range(256)) * 2 + [71, 85, 91])
    tok = dummy()
    schedule = Request(0, (128, 336, 515), "auto")
    _, auto = serve(net, tok, None, prompt, schedule, detail=True, limit=1)
    _, expected = serve(net, tok, None, prompt, schedule, generate=False)
    assert auto.stats["blocks"] == 3
    diff = compare(auto, expected)
    assert diff["key"] == diff["value"] == diff["logits"] == 0
