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


def model_and_data():
    pytest.importorskip("mlx_lm.models.qwen3")
    from experiments.folio_validate import synthetic

    rng = np.random.default_rng(998)
    mx.random.seed(398970)
    net = synthetic(64)

    def row(n):
        return rng.integers(0, 256, n).tolist()

    doc = Book(row(448), row(418))
    ask = dict(free=doc.prefix[:8], tails=[row(i) for i in (84, 73, 55)])
    pair = SimpleNamespace(split="train", article=0, open=lambda: doc, requests=lambda: ask)
    return net, doc, pair


def test_order_cost_and_private_index(monkeypatch, tmp_path):
    from experiments.folio_trial import smoke
    from src import folio_run
    from src.folio_handles import commit

    net, doc, pair = model_and_data()
    calls = []
    init = folio_run.retained

    def write(net, text, *args, **kwargs):
        assert isinstance(text, Book) and not calls
        assert text.prefix == doc.prefix[:384]
        results = init(net, text, *args, **kwargs)
        calls.append("written")
        return results

    monkeypatch.setattr(folio_run, "retained", write)
    incoming = pair.requests

    def ask():
        assert "written" in calls
        calls.append("asked")
        return incoming()

    pair.requests = ask
    item, checks = smoke(net, pair)
    assert item["commit"] == commit(item["writer"])
    assert item["n"] == 2 and len(item["calls"]) == 26 and len(checks) == 2
    assert len(item["trace"]) == 33 and all(c["one_error"] < 1.0e-4 for c in checks)
    assert calls == ["written", "asked", "asked"]
    assert item["max_drift"] < 1.0e-4 and item["disagreements"] == 0
    assert item["setup"] > 0 and item["serve"] > 0
    assert item["setup"] >= max(x["bill"] for x in item["writer"]["methods"].values())
    monkeypatch.setattr(folio_run, "BASE", tmp_path)
    sha = folio_run.persist("interface", 0, item)
    assert sha == commit(item)
    with pytest.raises(FileExistsError):
        folio_run.persist("interface", 0, dict(item, seed=-1))


def test_all_pilot_recipes():
    from experiments.folio_trial import recipes
    from src.folio_run import run

    net, doc, pair = model_and_data()
    item = run(net, pair, 192, recipes(128, True), 75, chunk=128, tile=128)
    assert item["n"] == 3 and item["ask"] == 84 + 73 + 55
    assert len(item["calls"]) == 57 and item["prefix"] == len(doc.prefix)
    assert {v["kept"] for v in item["writer"]["methods"].values()} == {8, 88, 152, 280, 448}
    assert sorted({v["offset"] for v in item["writer"]["methods"].values()}) == [8, len(doc.prefix)]
