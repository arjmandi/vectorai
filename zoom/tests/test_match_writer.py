from types import SimpleNamespace

import numpy as np
import pytest

from src.folio_handles import Book

mx = pytest.importorskip("mlx.core")


@pytest.fixture(autouse=True)
def cpu():
    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prior)


def setup():
    pytest.importorskip("mlx_lm.models.qwen3")
    from experiments.folio_validate import synthetic
    from src.match_writer import Fold, Match, Repack, Route, Write
    from src.spine_read import Exit

    rng = np.random.default_rng(9987)
    mx.random.seed(398970)
    model = synthetic(64)

    def inputs(n):
        return rng.integers(0, 256, n).tolist()

    doc = Book(inputs(179), inputs(184))
    queries = dict(free=doc.prefix[:8], tails=[inputs(i) for i in [3, 20, 45]])
    pair = SimpleNamespace(split="train", article=0, open=lambda: doc, requests=lambda: queries)
    methods = [
        Write("key", "none", 34, "keydiff"),
        Write("peak", "repeat", 34),
        Write("slope", "repeat", 34, "peak", "slope", True),
        Write("center", "old", 34, "peak", "response"),
        Write("mean", "future", 34, "mean", "response"),
        Write("turn", "future", 34, "peak", "slope"),
        Fold("project", "turn", "paired", True),
        Match("raw", "future", 34, "uniform", "raw"),
        Match("rms", "repeat", 34, "uniform", "reference"),
        Match("base", "repeat", 34, "energy", "relative", 0),
        Repack("padded", "base", 10**6),
        Match("velocity", "future", 34, "energy", "slope", 12, True),
        Route("last", "full", Exit(2, "copy")),
        Route("last2", "base", Exit(2, "copy")),
        Route("frozen", "velocity", Exit(1, "state", 3)),
        Route("learn", "turn", Exit(1, "slope", 2)),
    ]
    return model, doc, pair, methods


@pytest.mark.parametrize("dual", [False, True])
def test_invocation(monkeypatch, dual):
    from src import match_run
    from src.folio_score import check_trace, summarize

    net, doc, pair, menu = setup()
    prepare = match_run.prepare
    request = pair.requests
    order = []

    def pack(net, text, *args, **kw):
        assert isinstance(text, Book) and not order
        r = prepare(net, text, *args, **kw)
        order.append("write")
        return r

    def ask():
        assert order == ["write"]
        order.append("read")
        return request()

    pair.requests = ask
    monkeypatch.setattr(match_run, "prepare", pack)
    item = match_run.run(
        net,
        pair,
        48,
        menu,
        344,
        chunk=32,
        gap=1,
        guard=8,
        limit=15,
        dual=dual,
        cold=True,
        show=False,
    )
    assert order == ["write", "read"]
    assert item["cold_drift"] < 5e-5
    assert len(check_trace(item)) == 20
    assert len(summarize(item, {0: (1, 0), 1: (3, 1), 2: (0, 0)}, [0, 1, 2])) == 20
    t = item["writer"]["methods"]
    for r in t.values():
        assert r["slots"] >= r["useful"] and r["useful"] == r["kept"] * r["heads"]
    assert t["base"]["slots"] == t["base"]["useful"] == 58 * 6
    assert t["base"]["bytes"] <= t["padded"]["bytes"]
    assert t["base"]["groups"] >= t["padded"]["groups"] == 3
    assert t["base"]["stages"].split("|")[:-1] == t["padded"]["stages"].split("|")[:-1]
    assert t["frozen"]["stages"].split("|").count("record") == 1
    assert "write" not in t["frozen"]["stages"]
    assert t["rms"]["fallbacks"] == 0 and t["raw"]["kept"] == 58
    for a, b in (("base", "padded"), ("last", "full"), ("last2", "base")):
        d, _ = match_run.drift(item["calls"], a, b)
        assert d < 5e-5


def test_reproduction():
    from src.match_run import run
    from src.spine_calls import run as baseline
    from src.spine_writer import Fold, Route, Write

    net, doc, pair, all_methods = setup()
    menu = [
        r
        for r in all_methods
        if isinstance(r, (Write, Fold, Route)) and r.name not in ("last2", "frozen")
    ]
    trial = dict(chunk=32, gap=1, guard=8, limit=15, dual=True, show=False)
    x = run(net, pair, 48, menu, 738, **trial)
    y = baseline(net, pair, 48, menu, 738, **trial)
    for a, b in zip(x["calls"], y["calls"], strict=True):
        assert (a["name"], a["row"]) == (b["name"], b["row"])
        np.testing.assert_array_equal(a["logits"], b["logits"])
    for k, t in x["writer"]["methods"].items():
        v = y["writer"]["methods"][k]
        assert t["stages"] == v["stages"] and t["bytes"] == v["bytes"]


def test_invalid():
    from src.match_writer import Match, apportion

    with pytest.raises(ValueError):
        Match("bad", "actual", 24, "published", "reference")
    with pytest.raises(ValueError):
        apportion("published", 57, np.ones((3, 4, 256)))
    with pytest.raises(ValueError):
        apportion("uniform", 128, np.ones((3, 4, 12)))
