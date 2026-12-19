from dataclasses import replace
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


def setup(monkeypatch, dtype):
    pytest.importorskip("mlx_lm.models.qwen3")
    from experiments.folio_validate import synthetic
    from src import match_writer
    from src.folio_handles import Book

    apportion = match_writer.apportion

    def allocation(method, size, energies):
        if method == "published":
            assert energies.shape[:2] == (3, 2) and size == 32
            return [[15, 49], [32, 32], [44, 20]]
        return apportion(method, size, energies)

    monkeypatch.setattr(match_writer, "apportion", allocation)
    rng = np.random.default_rng(3589)
    mx.random.seed(398970)
    model = synthetic(64)
    model.set_dtype(dtype)

    def tokens(n):
        return rng.integers(0, 256, n).tolist()

    doc = Book(tokens(179), tokens(184))
    queries = dict(free=doc.prefix[:8], tails=[tokens(i) for i in [3, 20, 45]])
    return model, SimpleNamespace(
        split="train", article=0, open=lambda: doc, requests=lambda: queries
    )


def test_plan():
    from src.bary_writer import PRIMARY, Bounded, Rule, pilot
    from src.match_menu import chart

    methods = pilot()
    assert len(chart(methods)) == 31
    assert {m.name for m in methods if isinstance(m, Bounded) and m.rule == Rule()} == {
        PRIMARY,
        "future_share",
    }
    with pytest.raises(ValueError):
        pilot(12)
    m = next(z for z in methods if z.name == PRIMARY)
    for problem in (dict(rule=None), dict(fix="clip"), dict(method="relative"), dict(tangent=True)):
        with pytest.raises(ValueError):
            replace(m, **problem)


@pytest.mark.parametrize("dtype", (mx.float32, mx.bfloat16))
def test_full_reader(monkeypatch, dtype):
    from src import bary_run
    from src.bary_audit import COPIES, require
    from src.bary_writer import pilot
    from src.folio_score import check_trace, summarize
    from src.match_run import drift

    net, pair = setup(monkeypatch, dtype)
    methods = pilot(32)
    order = []
    prepare = bary_run.prepare
    request = pair.requests

    def start(*args, **kwargs):
        assert not order
        r = prepare(*args, **kwargs)
        order.append("write")
        return r

    def ask():
        assert order == ["write"]
        order.append("read")
        return request()

    pair.requests = ask
    monkeypatch.setattr(bary_run, "prepare", start)
    x = bary_run.run(
        net, pair, 48, methods, 3040, chunk=32, gap=1, guard=8, limit=15, dual=True, show=False
    )
    assert order == ["write", "read"]
    assert len(check_trace(x)) == 31
    truth = {0: (1, 0), 1: (3, 1), 2: (0, 0)}
    assert len(summarize(x, truth, [0, 1, 2])) == 31
    require(x["audit"], [z.name for z in methods], 0, 32 * 6)
    for name, parent in COPIES.items():
        err, _ = drift(x["calls"], name, parent)
        if name != "back":
            assert err < (1e-4 if dtype == mx.float32 else 0.1)
    info = x["writer"]["methods"]
    for name in ("share_1_1", "raw", "ridge", "published", "clip"):
        assert info[name]["useful"] == 6 * 56
        assert info[name]["stages"].split("|")[:4] == info["published"]["stages"].split("|")[:4]
    for name in ("clip", "ridge"):
        assert info[name]["stages"].count("fit_published") == 1
    assert "write" not in info["future_share"]["stages"]
    assert "record" in info["future_share"]["stages"]
    assert "repeat" not in info["future_share"]["stages"]
    audit = {r["name"]: r for r in x["audit"]}
    assert audit["clip"]["outside"] == audit["share_1_1"]["outside"] == 0
    assert audit["no_pad"]["outside"] == audit["published"]["outside"]
    with pytest.raises(ArithmeticError):
        require([{**audit["share_1_1"], "outside": 1}], ["share_1_1"], 0, 32 * 6)
    with pytest.raises(ValueError):
        require(x["audit"], [z.name for z in methods], 1, 32 * 6)


def test_catch_changed_support(monkeypatch):
    from src.bary_audit import audit
    from src.bary_run import prepare
    from src.bary_writer import pilot

    net, pair = setup(monkeypatch, mx.float32)
    frames, _, _ = prepare(net, pair.open(), pilot(32), 48, dict(chunk=32, gap=1, limit=16))
    parent = frames["equal"].banks[0]
    b = parent.blocks[0]
    frames["equal"].banks[0] = replace(
        parent, blocks=(replace(b, key=b.key + 1), *parent.blocks[1:])
    )
    with pytest.raises(ArithmeticError):
        audit(frames, 0)


def test_only_train(monkeypatch):
    from src.bary_run import run
    from src.bary_writer import pilot

    net, pair = setup(monkeypatch, mx.float32)
    pair.split = "dev"
    with pytest.raises(ValueError):
        run(net, pair, 48, pilot(), 3)
