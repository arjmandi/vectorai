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


def fixture():
    pytest.importorskip("mlx_lm.models.qwen3")
    from experiments.folio_validate import synthetic
    from src.spine_read import Exit
    from src.spine_writer import Fold, Route, Write

    mx.random.seed(9812333)
    net = synthetic(64)
    rng = np.random.default_rng(9987)

    def inputs(n):
        return rng.integers(0, 256, n).tolist()

    doc = Book(inputs(203), inputs(204))
    req = dict(free=doc.prefix[:8], tails=[inputs(i) for i in [31, 22, 44]])
    pair = SimpleNamespace(split="train", article=0, open=lambda: doc, requests=lambda: req)
    menu = [
        Write("prior", "none", 34, "keydiff"),
        Write("stride", "none", 34, "stride"),
        Write("tail", "none", 34, "trail"),
        Write("old", "old", 34),
        Write("repeat", "repeat", 34, "peak", "response"),
        Write("radial", "repeat", 34, "peak", "slope", True),
        Write("mean", "future", 34, "mean", "response"),
        Write("future", "future", 34),
        Write("fitted", "future", 34, "peak", "slope"),
        Fold("flat", "fitted", "fold"),
        Fold("rotate", "fitted", "paired", True),
        Fold("zero", "fitted", "drop"),
        Route("ordinary", "full", Exit(2, "copy")),
        Route("moving", "fitted", Exit(1, "slope", 2)),
        Route("other", "full", Exit(1, "slope", 2)),
        Route("narrow", "rotate", Exit(1, "copy")),
        Route("lens", "future", Exit(1, "two_first")),
        Route("quick", "future", Exit(1, "early")),
    ]
    return net, doc, pair, menu


@pytest.mark.parametrize("dual", [False, True])
def test_controlled_writer(monkeypatch, dual):
    from src import spine_calls
    from src.folio_score import charges, check_trace, summarize

    net, doc, pair, menu = fixture()
    seen = []
    writer = spine_calls.writer
    requests = pair.requests

    def write(net, text, *args, **kwargs):
        assert isinstance(text, Book) and not seen
        out = writer(net, text, *args, **kwargs)
        seen.append("done")
        return out

    def request():
        assert seen == ["done"]
        seen.append("read")
        return requests()

    pair.requests = request
    monkeypatch.setattr(spine_calls, "writer", write)
    x = spine_calls.run(
        net, pair, 48, menu, 398, show=False, chunk=32, gap=1, guard=8, dual=dual, cold=True
    )
    by = check_trace(x)
    assert seen == ["done", "read"] and x["cold_drift"] < 5e-5
    assert x["disagreements"] == 0 and x["max_drift"] < 5e-5
    assert len(by) == len(menu) + 4 == 22
    assert all(len(t) == 3 for t in by.values())
    np.testing.assert_allclose(
        [r["logits"] for r in by["ordinary"]], [r["logits"] for r in by["native"]], atol=5e-5
    )
    info = x["writer"]["methods"]
    assert info["moving"]["stages"].split("|").count("record") == 1
    assert info["other"]["stages"] == "record|path_1_slope"
    assert info["moving"]["bytes"] > info["fitted"]["bytes"]
    assert info["rotate"]["bytes"] > info["flat"]["bytes"]
    assert info["fitted"]["bytes"] > info["flat"]["bytes"]
    assert info["prior"]["stages"].startswith("write" if dual else "record")
    assert info["fitted"]["stages"] == "record|probes_future|rank_future_peak|fit_fitted"
    assert "write" not in info["other"]["stages"]
    assert "repeat" not in info["moving"]["stages"]
    assert info["zero"]["stages"].endswith("fit_fitted|project_zero")
    assert info["future"]["bytes"] == info["zero"]["bytes"]
    rows = summarize(x, {0: (1, 0), 1: (3, 1), 2: (0, 0)}, [0, 1, 2])
    assert len(rows) == len(by) == len(charges(rows))


def test_short_and_bad():
    from src.spine_calls import run
    from src.spine_read import Exit
    from src.spine_writer import Route, Write, construct

    net, doc, pair, menu = fixture()
    simple = menu[:3]
    x = run(
        net, pair, 48, simple, 997, show=False, short=True, warm=111, cold=True, guard=8, chunk=32
    )
    assert x["short"] and x["prefix"] == 111 and x["n"] == 2
    assert "record" not in x["writer"]["charges"]
    with pytest.raises(ValueError):
        construct(net, doc, 48, simple + simple)
    with pytest.raises(ValueError):
        Write("unknown", "none", 10, "mean")
    with pytest.raises(ValueError):
        Write("leak", "request", 10)
    with pytest.raises(ValueError):
        Route("bad", "native", Exit(2, "state"))
