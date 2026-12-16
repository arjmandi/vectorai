import json
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")


@pytest.fixture(autouse=True)
def cpu():
    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prior)


def fake():
    return SimpleNamespace(
        decode=lambda ids: "".join(chr(65 + n % 26) for n in ids),
        eos_token_id=1000,
        get_vocab=lambda: {},
        chat_template=None,
        clean_up_tokenization_spaces=False,
    )


@pytest.mark.parametrize("index", [0, 1])
def test_one_queue(index):
    pytest.importorskip("mlx_lm")
    from experiments.folio_validate import synthetic
    from experiments.stable_live import check_rows, digest, session, summary
    from src.stable_read import METHODS

    mx.random.seed(5536)
    net = synthetic(128)
    prompts = [(*range(n), 188, 144) for n in (71, 119, 143, 169)]
    order = list(METHODS)[::-1]
    out = session(net, fake(), prompts, index, "brief", order, limit=1)
    check_rows(out, prompts, index, "brief", order, 1)
    assert digest(out) == digest(json.loads(json.dumps(out)))
    assert all(t["discrepancy"] == 0 for t in out if t["method"] != "existing")
    totals = list(summary(out))
    assert len(totals) == 8
    for t in totals:
        assert t["n"] == 4 and t["fresh_tokens"] == 510
        assert t["fresh_tokens"] >= t["reuse_tokens"] > 0
        assert t[t["method"] + "_ratio"] == 1 and not t[t["method"] + "_wins"]
    out[0]["reuse_tokens"] += 1
    with pytest.raises(ValueError):
        check_rows(out, prompts, index, "brief", order, 1)
    with pytest.raises(ValueError):
        check_rows(out[:-1], prompts, index, "brief", order, 1)


def test_select(monkeypatch):
    pytest.importorskip("mlx_lm")
    from experiments import stable_live

    def cases(task):
        for i in range(76):
            for role in ("progress",) if task.startswith("test") else ("brief", "original"):
                yield SimpleNamespace(task=task, row=i, role=role, name=f"{task}-{role}-{i}")

    monkeypatch.setattr(stable_live, "waves", cases)
    a = stable_live.roster()
    assert a == stable_live.roster() and len(a) == 18
    for c, order in a:
        assert (c.task, c.row) != ("test1", 45)
        assert sorted(order) == sorted(stable_live.METHODS)
