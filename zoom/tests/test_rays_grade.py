import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("orjson")
pytest.importorskip("sklearn")

from experiments import rays_grade as driver  # noqa: E402
from src.rays_data import VOLUMES  # noqa: E402
from src.rays_score import metrics  # noqa: E402
from src.tangent import Memory, response  # noqa: E402
from src.tangent_data import save  # noqa: E402


def test_block_and_request_grouping(monkeypatch, tmp_path):
    rng = np.random.default_rng(952)
    monkeypatch.setattr(driver, "FOLDER", tmp_path)
    monkeypatch.setattr(driver, "digest", lambda _: "a" * 64)
    rngq = rng.normal(size=(561, 32)).astype("f")
    q = SimpleNamespace(q=rngq, ptr=np.array([0, 5, 45, 520, 561]), owner=np.array(VOLUMES))
    original = {}
    for i, book in enumerate(VOLUMES):
        n = 8 + i
        m = Memory(rng.normal(size=(n, 32)), np.zeros(n), rng.normal(size=(n, 32))).cast()
        original[book] = m
        save(tmp_path / f"fit-{book}-00.npz", dict(correct=m, wrong=Memory(m.k, m.b, -m.v)))
    monkeypatch.setattr(driver, "original", lambda b, _: original[b])
    names, x, mass, record = driver.head_table(q, 0)
    assert record["tokens"] == len(rngq) and names == ["correct", "wrong"]
    for j, t in enumerate(driver.PROBES):
        assert metrics(x[j, 0].sum(0))["relative"] < 1.0e-12
        assert metrics(x[j, 1].sum(0))["paired"] == pytest.approx(2.0)
        for k, b in enumerate(VOLUMES):
            ref = response(q.q.astype(float) * t, original[b]).z - np.log(len(original[b].v))
            expected = np.add.reduceat(ref, q.ptr[:-1])
            for n in range(3):
                np.testing.assert_allclose(mass[j, n, :, k], expected, atol=1.0e-10)
    stored = driver.head_table(q, 0)
    np.testing.assert_array_equal(x, stored[1])
    np.testing.assert_array_equal(mass, stored[2])
    monkeypatch.setattr(driver, "digest", lambda _: "b" * 64)
    with pytest.raises(ArithmeticError):
        driver.head_table(q, 0)


def test_matching_source_buckets(monkeypatch, tmp_path):
    for i, b in enumerate(VOLUMES):
        token = f"example{b}"
        (tmp_path / f"{b}.json").write_text(
            json.dumps({"docs": [token, "common word here"], "questions": [token]})
        )
        value = np.eye(4)[i]
        np.savez(
            tmp_path / f"{b}.npz", book=value, paragraphs=np.vstack((value, np.zeros_like(value)))
        )
    monkeypatch.setattr(driver, "source", lambda i: tmp_path / f"{i}.json")
    monkeypatch.setattr(driver, "archive", lambda i, _: tmp_path / f"{i}.npz")
    controls = driver.book_scores(SimpleNamespace(owner=VOLUMES, hidden=np.eye(4)))
    for k, item in controls.items():
        expected = np.arange(4) if k != "largest" else np.zeros(4)
        np.testing.assert_array_equal(item.argmax(axis=1), expected)
