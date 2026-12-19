from dataclasses import asdict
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


def test_padded_count():
    from src.match_score import QWEN, budget

    x = dict(kept=216, heads=288, slots=216 * 288, useful=216 * 288, stop=36, tail=0, mode="normal")
    assert budget(x, 58) == QWEN.charge(58, 216, 36)
    assert budget(dict(x, slots=x["slots"] + 17), 58) - budget(x, 58) == 58 * 17 * 1024
    tmp = dict(x, mode="two_far", stop=21, tail=1)
    assert budget(tmp, 58) == QWEN.charge(58, 216, 21, 1, "two_first")
    with pytest.raises(ValueError):
        budget(dict(tmp, slots=x["slots"] + 1), 58)


def test_full_trace():
    pytest.importorskip("mlx_lm.models.qwen3")
    from mlx_lm.models.qwen3 import Model, ModelArgs

    from src.folio_handles import Book
    from src.match_budget import PROFILE
    from src.match_local import observe
    from src.match_menu import pilot
    from src.match_run import run
    from src.match_score import articles, diagnostics, overall, pooled, verify

    if not PROFILE.exists():
        pytest.skip("External schedule unavailable")
    mx.random.seed(398970)
    r = np.random.default_rng(7633)

    def tokens(n):
        return r.integers(0, 256, n).tolist()

    doc = Book(tokens(384), tokens(384))
    req = dict(free=doc.prefix[:8], tails=[tokens(48), tokens(48)])
    pair = SimpleNamespace(split="train", article=0, open=lambda: doc, requests=lambda: req)
    cfg = ModelArgs(
        model_type="qwen3",
        hidden_size=64,
        num_hidden_layers=36,
        intermediate_size=64,
        num_attention_heads=32,
        rms_norm_eps=1e-6,
        vocab_size=256,
        num_key_value_heads=8,
        max_position_embeddings=2048,
        rope_theta=5e6,
        head_dim=64,
        tie_word_embeddings=True,
    )
    net = Model(cfg)
    net.eval()
    mx.eval(net.parameters())
    menu = pilot(32)
    opts = dict(chunk=256, limit=96, dual=True)
    x = run(net, pair, 96, menu, 321, cold=True, show=False, observe=observe, **opts)
    assert len(verify(x, menu, 321, req["tails"], 96, opts)) == 43
    assert x["writer"]["config"][0]["plan"] == asdict(menu[0])
    rows = articles(x, {0: (1, 0), 1: (3, 1)}, [0, 1])
    summary = overall(rows, x["calls"])
    assert len(rows) == len(summary) == 43
    linked = {r["name"]: r for r in summary}
    assert linked["native"]["read_ratio"] == 1.0 and linked["native"]["mac_ratio"] == 1.0
    assert linked["last"]["mac"] < linked["native"]["mac"]
    assert linked["published"]["mac"] >= linked["no_pad"]["mac"]
    assert linked["published"]["mac"] <= linked["one_group"]["mac"]
    local = pooled(diagnostics(x))
    by = {r["name"]: r for r in local}
    assert by["full"]["relative"] == 0 and by["last"]["relative"] == 0
    with pytest.raises(ValueError):
        verify(x, menu, 322, req["tails"], 96, opts)
    with pytest.raises(ValueError):
        verify(x, menu[::-1], 321, req["tails"], 96, opts)
    with pytest.raises(ValueError):
        diagnostics(dict(x, trace=x["trace"][:-1]))
