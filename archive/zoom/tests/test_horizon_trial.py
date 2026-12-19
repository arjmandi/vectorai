from dataclasses import replace
from types import SimpleNamespace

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


def fake():
    from mlx_lm.models.qwen3 import Model, ModelArgs

    from src.folio_handles import Book
    from src.velocity_fit import DEPTHS, Gate
    from src.velocity_law import Probe
    from src.velocity_risk import Tail
    from src.velocity_window import LIVE

    mx.random.seed(3180)
    net = Model(
        ModelArgs(
            model_type="qwen3",
            hidden_size=64,
            num_hidden_layers=36,
            intermediate_size=128,
            num_attention_heads=8,
            num_key_value_heads=8,
            rms_norm_eps=1e-6,
            vocab_size=128,
            max_position_embeddings=2048,
            rope_theta=5e6,
            head_dim=64,
            tie_word_embeddings=True,
        )
    )
    net.eval()
    mx.eval(net.parameters())
    rng = np.random.default_rng(108)

    def ids(n):
        return rng.integers(128, size=n).tolist()

    doc = Book(ids(409), ids(410))
    suffixes = dict(free=doc.prefix[:8], tails=[ids(15), ids(9)])
    ref = SimpleNamespace(split="train", article=0, open=lambda: doc, requests=lambda: suffixes)
    model = Probe("pair", True, (rng.normal(size=(64, 4)), rng.normal(size=(64, 4))), np.zeros(4))
    gates = {
        m: [Gate(m, d, 0.1, 1, model if m == "change" else None) for d in DEPTHS]
        for m in ("change", "raw")
    }
    models = {
        s.name: (s, gates[s.method], Tail.from_stories([[-np.inf]] * 59, s.risk)) for s in LIVE
    }
    return net, ref, models


def test_full_menu(monkeypatch, tmp_path):
    from src import horizon_check, horizon_run
    from src.horizon_menu import ALIASES, DIRECT
    from src.horizon_store import paths, read, save
    from src.velocity_apply import QWEN

    # Synthetic validation must work before fetching the external head schedule.
    monkeypatch.setattr(
        "src.match_writer.public_budget",
        lambda k: np.tile([k // 2, 3 * k // 2, k, k, k, k, k, k], (36, 1)),
    )
    net, pair, models = fake()
    original = horizon_run.prepare
    req = pair.requests
    access = []

    def prepare(*args, **kwargs):
        assert not access
        r = original(*args, **kwargs)
        access.append("committed")
        return r

    def ask():
        assert access[0] == "committed"
        access.append("read")
        return req()

    pair.requests = ask
    monkeypatch.setattr(horizon_run, "prepare", prepare)
    monkeypatch.setattr(horizon_check, "QWEN", replace(QWEN, hidden=64))
    x, arrays = horizon_run.run(net, pair, models, short=True, show=False)
    assert access == ["committed", "read"]
    assert x["ask"] == 24 and x["prefix"] == 384
    receipt = save(pair, x, arrays, tmp_path)
    with pytest.raises(ValueError):
        save(pair, x, arrays, tmp_path)
    x, arrays, r = read(pair, True, tmp_path)
    assert r == receipt
    by, q, report, service, local = horizon_check.check(x, arrays, pair, models)
    assert len(by) == 32 and set(DIRECT) <= set(by)
    assert len(service) == 4 and report["n"] == 2
    assert report["replay_swaps"] == 0 and set(ALIASES).isdisjoint(row["name"] for row in local)
    assert q.state.shape == (2, 36, 64)
    assert x["nested"] == (16 + 32 + 64 + 3 * 24) * 288
    assert x["writer"]["methods"]["low"]["stages"].split("|")[-1] == "group_low"
    assert x["writer"]["methods"]["full"]["stages"] == "write"
    assert x["writer"]["methods"]["once"]["kept"] == 56
    assert x["writer"]["methods"]["at24_slope"]["mode"] == "slope"
    with pytest.raises(ArithmeticError):
        horizon_check.check(dict(x, nested=0), arrays, pair, models)
    with pytest.raises(ArithmeticError):
        horizon_check.check(dict(x, seconds=0), arrays, pair, models)
    t = paths(pair, True, tmp_path)[1]
    t.write_bytes(t.read_bytes() + b".")
    with pytest.raises(ArithmeticError):
        read(pair, True, tmp_path)


@pytest.mark.parametrize("seed", range(30))
def test_nested(seed):
    from src.horizon_menu import nested
    from src.match_writer import apportion

    k = 32 if seed % 2 else 192
    rng = np.random.default_rng(seed)
    q = np.sort(rng.integers(7, size=(3, 8, 4 * k)), axis=2)[:, :, ::-1]
    previous = None
    for level in (k // 2, k, 2 * k, 4 * k):
        n = np.array(nested(q, k, level))
        if previous is not None:
            assert np.all(n >= previous)
        if level == k:
            assert np.array_equal(n, apportion("energy", k, q))
        assert n.sum() == 3 * 8 * level
        assert n.min() >= k // 4 and n.max() <= 4 * k
        previous = n


def test_subset_coordinates():
    from src.folio_cache import Bank
    from src.horizon_support import subset

    v = mx.arange(2 * 48).reshape(2, 48, 1)
    first = Bank(120, v, v)
    extra = mx.zeros((2, 12, 1), v.dtype)
    new = mx.concatenate([v[:, :40], extra, v[:, 40:]], axis=1)
    larger = Bank(120, new, new)
    broken = Bank(120, new + 1, new)
    assert bool(subset(first, larger, [48, 48], [60, 60]))
    assert not bool(subset(first, broken, [48, 48], [60, 60]))
    with pytest.raises(ArithmeticError):
        subset(larger, first, [60, 60], [48, 48])
